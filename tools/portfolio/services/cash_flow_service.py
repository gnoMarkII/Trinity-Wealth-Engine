"""PortfolioCashFlowService — Deposit/Withdraw, Record Income, FX, Dividends."""
from datetime import date as date_type, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import math
import json
import uuid
from typing import Dict, List, Optional, Literal, Tuple

from tools.portfolio.domain.constants import _FLOAT_EPS, _MONEY_DP, CASH_THB_SYMBOL, CASH_USD_SYMBOL, _CASH_SYMBOLS
from tools.portfolio.domain.models import PortfolioState, Holding, DividendRound, IncomeRecord, _now_iso
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.events import SystemJournalEvent
from tools.portfolio.domain.mutation import PortfolioMutation
from tools.portfolio.domain.calculations import (
    active_trade_rows,
    add_passive_income,
    apply_cash_delta,
    calc_holding_currency,
    is_listed_security,
    is_recorded_dividend,
    MARKET_CURRENCY,
    match_recorded_dividends,
    recalc_all,
    remove_passive_income,
    resolve_dividend_withholding_rate,
    resolve_listing_market,
    resum_holding_dividends,
    resum_portfolio_dividends,
    seed_fx_if_missing,
)
from tools.portfolio.domain.errors import IncomeRecordNotFoundError, InsufficientCashError
from tools.portfolio.domain.validator import validate_portfolio_id
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort
from tools.portfolio.ports.price_port import MarketPricePort
from tools.portfolio.ports.journal_port import TradeJournalPort
from tools.portfolio.ports.dividend_port import DividendHistoryPort
from ._mutation_commit import commit_mutation


def _find_holding(state: PortfolioState, symbol: str):
    return next((h for h in state.holdings if h.symbol == symbol), None)


def _require_cash(state: PortfolioState, currency: Literal["THB", "USD"] = "THB"):
    sym = CASH_THB_SYMBOL if currency == "THB" else CASH_USD_SYMBOL
    cash = _find_holding(state, sym)
    if cash is None:
        cash = Holding(symbol=sym, asset_type="Cash", units=0.0, market_value_thb=0.0)
        state.holdings.append(cash)
    return cash


def _require_fx(state: PortfolioState) -> float:
    fx = state.fx_rates.get("USDTHB")
    if fx is None or fx <= 0:
        raise ValueError("ไม่พบ fx_rates.USDTHB ที่ valid ใน portfolio")
    return fx


class PortfolioCashFlowService:
    """Handles Deposit, Withdraw, Income Recording, FX updates, and Dividends sync."""

    def __init__(
        self,
        repo: PortfolioRepositoryPort,
        price_provider: MarketPricePort,
        dividend_provider: Optional[DividendHistoryPort] = None,
        journal_provider: Optional[TradeJournalPort] = None,
    ) -> None:
        self.repo = repo
        self.price_provider = price_provider
        self.dividend_provider = dividend_provider
        self.journal_provider = journal_provider

    # ------------------------------------------------------------------
    # Cash Flow (Deposit / Withdraw)
    # ------------------------------------------------------------------

    def manage_cash_flow(
        self,
        amount: float,
        action: Literal["deposit", "withdraw"],
        currency: Literal["THB", "USD"] = "THB",
        portfolio_id: str = "default",
    ) -> str:
        from filelock import Timeout
        from tools.tool_errors import LOCK_TIMEOUT
        try:
            res_str, _ = self._manage_cash_flow_internal(
                amount=amount, action=action, currency=currency, portfolio_id=portfolio_id
            )
            return res_str
        except Timeout:
            return LOCK_TIMEOUT.format(detail=f"portfolio lock '{portfolio_id}'")
        except Exception as e:
            return f"Error: {e}"

    def structured_manage_cash_flow(
        self,
        amount: float,
        action: Literal["deposit", "withdraw"],
        currency: Literal["THB", "USD"] = "THB",
        exchange_rate: Optional[float] = None,
        date: Optional[str] = None,
        notes: str = "",
        portfolio_id: str = "default",
        idempotency_key: Optional[str] = None,
    ) -> PortfolioState:
        _, state = self._manage_cash_flow_internal(
            amount=amount,
            action=action,
            currency=currency,
            exchange_rate=exchange_rate,
            date=date,
            notes=notes,
            portfolio_id=portfolio_id,
            idempotency_key=idempotency_key,
        )
        return state

    def _manage_cash_flow_internal(
        self,
        amount: float,
        action: Literal["deposit", "withdraw"],
        currency: Literal["THB", "USD"] = "THB",
        exchange_rate: Optional[float] = None,
        date: Optional[str] = None,
        notes: str = "",
        portfolio_id: str = "default",
        idempotency_key: Optional[str] = None,
    ) -> Tuple[str, PortfolioState]:
        try:
            amount_decimal = Decimal(str(amount))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError("amount must be a positive finite decimal") from exc
        if not amount_decimal.is_finite() or amount_decimal <= Decimal("0"):
            raise ValueError("amount must be a positive finite decimal")
        amount_float = float(amount_decimal)
        if not math.isfinite(amount_float) or amount_float <= 0:
            raise ValueError("amount is outside the supported numeric range")
        if action not in ("deposit", "withdraw"):
            raise ValueError("action ต้องเป็น 'deposit' หรือ 'withdraw'")
        if currency not in ("THB", "USD"):
            raise ValueError("currency ต้องเป็น 'THB' หรือ 'USD'")

        pid = validate_portfolio_id(portfolio_id)
        idempotency_key = str(idempotency_key or f"cashflow-{uuid.uuid4().hex}").strip()
        if not idempotency_key:
            raise ValueError("idempotency_key is required")
        request_payload = {
            "portfolio_id": pid,
            "action": action,
            "amount_native_decimal": str(amount_decimal),
            "currency": currency,
            "date": str(date or ""),
            "exchange_rate": str(exchange_rate) if exchange_rate is not None else None,
            "notes": str(notes or "").strip(),
        }
        request_digest = hashlib.sha256(
            json.dumps(request_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if date:
            try:
                parsed_occurred = datetime.fromisoformat(str(date).strip().replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError("date must be an ISO-8601 date or timestamp") from exc
            if parsed_occurred.tzinfo is None:
                parsed_occurred = parsed_occurred.replace(tzinfo=timezone.utc)
        else:
            parsed_occurred = datetime.now(timezone.utc)
        occurred_at_utc = parsed_occurred.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

        fx_rate_decimal: Optional[Decimal] = Decimal("1") if currency == "THB" else None
        fx_source_id: Optional[str] = "CURRENCY_IDENTITY" if currency == "THB" else None
        if currency == "USD":
            if exchange_rate is not None:
                try:
                    candidate = Decimal(str(exchange_rate))
                except (InvalidOperation, TypeError, ValueError) as exc:
                    raise ValueError("exchange_rate must be a positive finite decimal") from exc
                if not candidate.is_finite() or candidate <= Decimal("0"):
                    raise ValueError("exchange_rate must be a positive finite decimal")
                fx_rate_decimal = candidate
                fx_source_id = "REQUEST_SUPPLIED"
            else:
                try:
                    fetched_rate, fetched_source = self.price_provider.fetch_fx_rate(
                        date_str=occurred_at_utc[:10], fallback_rate=None
                    )
                    candidate = Decimal(str(fetched_rate))
                    if candidate.is_finite() and candidate > Decimal("0") and fetched_source in ("historical", "live"):
                        fx_rate_decimal = candidate
                        fx_source_id = f"market_price_provider:{fetched_source}"
                except Exception:
                    fx_rate_decimal = None
                    fx_source_id = None

        lookup_event = getattr(self.repo, "get_cash_flow_event", None)
        if callable(lookup_event):
            prior = lookup_event(pid, idempotency_key)
            if prior:
                if prior.get("request_digest") != request_digest:
                    raise ValueError("idempotency_key was reused for a different cash-flow request")
                return "[CASH FLOW] Duplicate request already committed.", self.repo.load_state(pid)

        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            # Recheck while holding the portfolio UnitOfWork lock to fence concurrent retries.
            if callable(lookup_event):
                prior = lookup_event(pid, idempotency_key)
                if prior:
                    if prior.get("request_digest") != request_digest:
                        raise ValueError("idempotency_key was reused for a different cash-flow request")
                    return "[CASH FLOW] Duplicate request already committed.", state
            if currency == "USD" and fx_rate_decimal is not None:
                seed_fx_if_missing(state, fx_rate_decimal)
            cash = _require_cash(state, currency)

            if action == "withdraw":
                if apply_cash_delta(cash.units, 0) < amount_decimal:
                    raise ValueError(
                        f"Insufficient cash in CASH_{currency} (requested: {amount_float:,.2f}, available: {cash.units:,.2f})"
                    )
                cash.units = apply_cash_delta(cash.units, -amount_decimal)
            else:
                cash.units = apply_cash_delta(cash.units, amount_decimal)

            res_str = (
                f"[{action.upper()}] {currency} | "
                f"{'+' if action == 'deposit' else '-'}{amount_decimal:,.2f} {currency} | "
                f"CASH_{currency} คงเหลือ: {cash.units:,.2f} {currency}"
            )

            content = f"**[CASH FLOW NOTE]** {action.upper()} {amount_float:,.2f} {currency}"
            if notes and notes.strip():
                content += f" — {notes.strip()}"
            recalc_all(state)
            signed_native_amount = amount_decimal if action == "deposit" else -amount_decimal
            signed_thb_amount = (
                (signed_native_amount * fx_rate_decimal).quantize(Decimal("0.01"))
                if fx_rate_decimal is not None else None
            )
            cash_flow_event = {
                "event_id": f"cashflow_{uuid.uuid4().hex}",
                "idempotency_key": idempotency_key,
                "request_digest": request_digest,
                "action": action,
                "amount_native_decimal": str(signed_native_amount),
                "currency": currency,
                "fx_rate_to_thb_decimal": str(fx_rate_decimal) if fx_rate_decimal is not None else None,
                "fx_source_id": fx_source_id,
                "amount_thb_decimal": str(signed_thb_amount) if signed_thb_amount is not None else None,
                "occurred_at_utc": occurred_at_utc,
                "flow_kind": "EXTERNAL_CONTRIBUTION",
                "flow_coverage_status": "COMPLETE" if signed_thb_amount is not None else "MISSING_FX",
            }
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=LedgerChange(kind="unchanged"),
                    durable_events=[{"event_type": "cash_flow_recorded", "payload": cash_flow_event}],
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="cash_flow_recorded",
                            message=content,
                            date_str=date,
                            metadata={"action": action, "currency": currency},
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )

            return res_str, state

    # ------------------------------------------------------------------
    # Income Recording
    # ------------------------------------------------------------------

    def record_income(
        self,
        income_type: Literal["Dividend", "Interest", "Rental", "Other"],
        amount_thb: float,
        source_symbol: Optional[str] = None,
        portfolio_id: str = "default",
    ) -> str:
        from filelock import Timeout
        from tools.tool_errors import LOCK_TIMEOUT
        try:
            res_str, _ = self._record_income_internal(
                income_type=income_type,
                amount_thb=amount_thb,
                source_symbol=source_symbol,
                portfolio_id=portfolio_id,
            )
            return res_str
        except Timeout:
            return LOCK_TIMEOUT.format(detail=f"portfolio lock '{portfolio_id}'")
        except Exception as e:
            return f"Error: {e}"

    def structured_record_income(
        self,
        income_type: Literal["Dividend", "Interest", "Rental", "Other"],
        amount_thb: float,
        source_symbol: Optional[str] = None,
        date: Optional[str] = None,
        notes: str = "",
        portfolio_id: str = "default",
    ) -> PortfolioState:
        _, state = self._record_income_internal(
            income_type=income_type,
            amount_thb=amount_thb,
            source_symbol=source_symbol,
            date=date,
            notes=notes,
            portfolio_id=portfolio_id,
        )
        return state

    def _record_income_internal(
        self,
        income_type: Literal["Dividend", "Interest", "Rental", "Other"],
        amount_thb: float,
        source_symbol: Optional[str] = None,
        date: Optional[str] = None,
        notes: str = "",
        portfolio_id: str = "default",
    ) -> Tuple[str, PortfolioState]:
        if amount_thb <= 0:
            raise ValueError("amount_thb ต้องมากกว่า 0")
        clean_src = source_symbol.strip().upper() if source_symbol else None
        if clean_src and clean_src in _CASH_SYMBOLS:
            raise ValueError(f"source_symbol ห้ามเป็น cash sentinel ({source_symbol})")
        if income_type == "Dividend" and not clean_src:
            # A dividend is stored as a payout round on its holding so a later sync keeps it.
            raise ValueError("เงินปันผลต้องระบุหุ้นที่จ่าย (source_symbol)")

        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            if clean_src:
                h = _find_holding(state, clean_src)
                if not h:
                    raise ValueError(f"ไม่พบสินทรัพย์ '{source_symbol}' ในพอร์ต")

            amount_d = Decimal(str(amount_thb))
            cash = _require_cash(state, "THB")
            cash.units = (Decimal(str(cash.units)) + amount_d).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

            today = _now_iso()
            income_date = (date or today)[:10]
            add_passive_income(state.summary, amount_d, income_date, today)
            income_id = f"inc_{uuid.uuid4().hex[:12]}"
            state.income_records = [
                *(state.income_records or []),
                IncomeRecord(
                    income_id=income_id,
                    income_type=income_type,
                    amount_thb=amount_d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
                    date=income_date,
                    source_symbol=clean_src,
                    notes=(notes or "").strip(),
                    recorded_at=today,
                ),
            ]
            if income_type == "Dividend":
                h = _find_holding(state, clean_src)
                # Net cash actually received; sync keeps it and drops the round it settles.
                self._replace_recorded_round(
                    h, income_id, self._recorded_dividend_round(state, h, income_id, amount_d, income_date)
                )
                resum_portfolio_dividends(state)

            tag_map = {"Dividend": "DIV", "Interest": "INT", "Rental": "RENT", "Other": "INCOME"}
            tag = tag_map.get(income_type, "INCOME")
            src_str = f" จาก {clean_src}" if clean_src else ""
            res_str = (
                f"[{tag}] +{amount_thb:,.2f} THB{src_str} | "
                f"passive_income_ytd: {state.summary.passive_income_ytd:,.2f} | "
                f"เงินสดคงเหลือ: {cash.units:,.2f} บาท"
            )

            src_note = f" ({clean_src})" if clean_src else ""
            content = f"**[INCOME NOTE - {income_type}{src_note}]** +{amount_thb:,.2f} THB"
            if notes and notes.strip():
                content += f" — {notes.strip()}"
            recalc_all(state)
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=LedgerChange(kind="unchanged"),
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="income_recorded",
                            message=content,
                            date_str=date,
                            metadata={"income_type": income_type, "source_symbol": clean_src, "income_id": income_id},
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )

            return res_str, state

    def edit_income(
        self,
        income_id: str,
        amount_thb: Optional[float] = None,
        date: Optional[str] = None,
        notes: Optional[str] = None,
        portfolio_id: str = "default",
    ) -> PortfolioState:
        """Correct a recorded income in place (same income_id): amount, date and/or notes.

        Equivalent to reversing the old entry and recording the new one in one transaction:
        cash moves by the difference, this year's total and the dividend round are rebuilt.
        Type and paying symbol cannot change — delete and record again for that.
        """
        if amount_thb is None and date is None and notes is None:
            raise ValueError("ต้องระบุอย่างน้อยหนึ่งค่าที่จะแก้ (amount_thb, date, notes)")
        if amount_thb is not None and amount_thb <= 0:
            raise ValueError("amount_thb ต้องมากกว่า 0")
        clean_id = (income_id or "").strip()
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            record = next((r for r in (state.income_records or []) if r.income_id == clean_id), None)
            if record is None:
                raise IncomeRecordNotFoundError(f"ไม่พบรายการรายได้ '{income_id}'")

            old_amount = Decimal(str(record.amount_thb))
            new_amount = (Decimal(str(amount_thb)) if amount_thb is not None else old_amount).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            new_date = date[:10] if date else record.date
            new_notes = notes.strip() if notes is not None else record.notes
            today = _now_iso()

            changes = []
            if new_amount != old_amount:
                changes.append(f"amount {old_amount:,.2f} → {new_amount:,.2f}")
            if new_date != record.date:
                changes.append(f"date {record.date} → {new_date}")
            if new_notes != record.notes:
                changes.append("notes")
            if not changes:
                raise ValueError("ไม่มีการเปลี่ยนแปลง")

            cash = _require_cash(state, "THB")
            delta = new_amount - old_amount
            if delta < 0 and apply_cash_delta(cash.units, 0) < -delta:
                raise InsufficientCashError(
                    f"เงินสด THB ไม่พอสำหรับลดยอดรายได้นี้ (ต้องหักคืน {-delta:,.2f}, มี {Decimal(str(cash.units)):,.2f})"
                    " — ฝากเงินหรือปรับยอดเงินสดก่อน"
                )
            cash_before = Decimal(str(cash.units))
            # Nothing is persisted unless commit_mutation runs, so a bad date aborts cleanly.
            remove_passive_income(state.summary, old_amount, record.date, today)
            add_passive_income(state.summary, new_amount, new_date, today)
            cash.units = apply_cash_delta(cash.units, delta)


            updated = record.model_copy(update={"amount_thb": new_amount, "date": new_date, "notes": new_notes})
            state.income_records = [updated if r.income_id == clean_id else r for r in state.income_records]

            if record.income_type == "Dividend" and record.source_symbol:
                h = _find_holding(state, record.source_symbol)
                if h is not None:
                    self._replace_recorded_round(
                        h, clean_id, self._recorded_dividend_round(state, h, clean_id, new_amount, new_date)
                    )
                resum_portfolio_dividends(state)

            src_note = f" ({record.source_symbol})" if record.source_symbol else ""
            message = (
                f"**[INCOME EDITED - {record.income_type}{src_note}]** {' | '.join(changes)}"
                f" | cash {cash_before:,.2f} -> {Decimal(str(cash.units)):,.2f}"
            )
            recalc_all(state)
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=LedgerChange(kind="unchanged"),
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="income_edited",
                            message=message,
                            date_str=None,
                            metadata={"income_id": clean_id, "income_type": record.income_type,
                                      "source_symbol": record.source_symbol},
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )
            return state

    def delete_income(self, income_id: str, portfolio_id: str = "default") -> PortfolioState:
        """Reverse one recorded income: take its cash back, its YTD share and its dividend round.

        Raises IncomeRecordNotFoundError when the id is unknown and InsufficientCashError when THB cash can no longer
        cover the reversal (the money was spent), so cash never goes negative.
        """
        clean_id = (income_id or "").strip()
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            record = next((r for r in (state.income_records or []) if r.income_id == clean_id), None)
            if record is None:
                raise IncomeRecordNotFoundError(f"ไม่พบรายการรายได้ '{income_id}'")

            amount_d = Decimal(str(record.amount_thb))
            cash = _require_cash(state, "THB")
            if apply_cash_delta(cash.units, 0) < amount_d:
                raise InsufficientCashError(
                    f"เงินสด THB ไม่พอสำหรับหักคืนรายได้นี้ (ต้องการ {amount_d:,.2f}, มี {Decimal(str(cash.units)):,.2f})"
                    " — ฝากเงินหรือปรับยอดเงินสดก่อน"
                )
            cash_before = Decimal(str(cash.units))
            cash.units = apply_cash_delta(cash.units, -amount_d)

            today = _now_iso()
            remove_passive_income(state.summary, amount_d, record.date, today)
            state.income_records = [r for r in state.income_records if r.income_id != clean_id]

            if record.income_type == "Dividend" and record.source_symbol:
                h = _find_holding(state, record.source_symbol)
                if h is not None:
                    self._replace_recorded_round(h, clean_id, None)
                resum_portfolio_dividends(state)

            src_note = f" ({record.source_symbol})" if record.source_symbol else ""
            message = (
                f"**[INCOME DELETED - {record.income_type}{src_note}]** -{amount_d:,.2f} THB"
                f" | date {record.date} | cash {cash_before:,.2f} -> {Decimal(str(cash.units)):,.2f}"
            )
            recalc_all(state)
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=LedgerChange(kind="unchanged"),
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="income_deleted",
                            message=message,
                            date_str=None,
                            metadata={
                                "income_id": clean_id,
                                "income_type": record.income_type,
                                "source_symbol": record.source_symbol,
                            },
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )
            return state

    # ------------------------------------------------------------------
    # FX & Dividends
    # ------------------------------------------------------------------

    def _dated_usd_fx(self, date_iso: str, fallback_fx) -> Tuple[Optional[Decimal], str]:
        """USDTHB for a dividend date: dated market rate, else the portfolio rate (flagged).

        Returns (None, "unavailable") when neither exists, so callers fail closed.
        """
        try:
            fx_raw, fx_source = self.price_provider.fetch_fx_rate(date_str=date_iso, fallback_rate=None)
            if fx_source in ("historical", "live") and fx_raw and fx_raw > 0:
                return Decimal(str(fx_raw)), fx_source
        except Exception:
            pass
        if fallback_fx is not None and Decimal(str(fallback_fx)) > 0:
            return Decimal(str(fallback_fx)), "portfolio_current"
        return None, "unavailable"

    def _recorded_dividend_round(
        self, state: PortfolioState, h: Holding, income_id: str, amount_d: Decimal, income_date: str
    ) -> DividendRound:
        """Build the round for a recorded dividend: THB actually received, plus its USD
        equivalent at the payment date's FX for USD holdings (fail-closed without FX)."""
        units_d = Decimal(str(h.units or 0))
        amount_q = amount_d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        currency, fx_d, fx_source, native_d = "THB", Decimal("1"), "native", amount_q
        if calc_holding_currency(h) == "USD":
            portfolio_fx = state.fx_rates.get("USDTHB")
            fx_d, fx_source = self._dated_usd_fx(income_date, portfolio_fx if portfolio_fx and portfolio_fx > 0 else None)
            if fx_d is None:
                raise ValueError(
                    f"ไม่มีอัตรา USDTHB ของวันที่ {income_date} และพอร์ตไม่มี fx_rates.USDTHB ที่ valid"
                    f" — บันทึกปันผล {h.symbol} (หุ้น USD) ไม่ได้จนกว่าจะอัปเดต FX"
                )
            currency = "USD"
            native_d = (amount_q / fx_d).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        return DividendRound(
            symbol=h.symbol,
            ex_date=income_date,
            pay_date=income_date,
            dps=float((native_d / units_d).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)) if units_d > 0 else 0.0,
            currency=currency,
            units_held=float(units_d),
            status="received",
            gross_native=float(native_d),
            net_native=float(native_d),
            gross_thb=float(amount_q),
            tax_rate=0.0,
            net_thb=float(amount_q),
            fx_rate=float(fx_d),
            fx_source=fx_source,
            origin="recorded",
            income_id=income_id,
        )

    @staticmethod
    def _replace_recorded_round(h: Holding, income_id: str, new_round: Optional[DividendRound]) -> None:
        """Swap (or drop, when new_round is None) the round linked to income_id, then re-sum."""
        rounds = [r for r in (h.dividend_rounds or []) if r.income_id != income_id]
        if new_round is not None:
            rounds.append(new_round)
        h.dividend_rounds = sorted(rounds, key=lambda r: r.ex_date, reverse=True)
        # A manual total is the user's own figure; leave it alone.
        if h.dividend_source != "manual":
            resum_holding_dividends(h)

    def fetch_fx_rate(
        self, date_str: Optional[str] = None, fallback_rate: Optional[float] = None
    ) -> Tuple[float, Literal["historical", "live", "fallback"]]:
        return self.price_provider.fetch_fx_rate(date_str=date_str, fallback_rate=fallback_rate)

    def fetch_latest_price(self, symbol: str, currency: Literal["THB", "USD"] = "THB") -> Optional[float]:
        return self.price_provider.fetch_price(symbol, currency)

    def sync_dividends_from_history(self, portfolio_id: str = "default"):
        """Fetch dividend history through the port and persist derived totals atomically."""
        if self.dividend_provider is None:
            raise RuntimeError("Dividend history provider is not configured")

        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            # Only exchange-listed securities have a market dividend feed; funds, gold,
            # cash and PVD are never looked up by ticker.
            candidates = [
                holding
                for holding in state.holdings
                if is_listed_security(holding)
                and holding.status == "active"
                and holding.dividend_source != "manual"
            ]
            markets = {h.symbol: resolve_listing_market(h) for h in candidates}
            targets = [h for h in candidates if markets[h.symbol] is not None]
            skipped_no_market = [h.symbol for h in candidates if markets[h.symbol] is None]
            skipped_manual = [
                holding.symbol
                for holding in state.holdings
                if holding.asset_type not in ("Cash", "PVD") and not holding.symbol.upper().startswith("PVD_") and holding.dividend_source == "manual"
            ]
            if not targets:
                return {
                    "synced_symbols": 0,
                    "total_rounds": 0,
                    "total_received_rounds": 0,
                    "total_upcoming_rounds": 0,
                    "total_dividend_thb": 0.0,
                    "total_upcoming_thb": 0.0,
                    "skipped_manual": skipped_manual,
                    "skipped_no_market": skipped_no_market,
                    "fx_estimated_rounds": [],
                    "replaced_by_recorded": [],
                    "details": {},
                }

            histories = self.dividend_provider.fetch_dividend_history(
                [h.symbol for h in targets], markets={h.symbol: markets[h.symbol] for h in targets}
            )
            trade_rows = uow.read_trade_log_locked()
            portfolio_fx = state.fx_rates.get("USDTHB")
            fallback_fx = portfolio_fx if portfolio_fx and portfolio_fx > 0 else None
            details: Dict[str, List[Dict]] = {}
            total_rounds = total_received_rounds = total_upcoming_rounds = 0
            total_received_thb_d = Decimal("0")
            total_upcoming_thb_d = Decimal("0")
            # USD rounds valued at the portfolio's current rate (no dated market FX found).
            fx_estimated_rounds: List[str] = []
            # "SYMBOL ex-date" of synced rounds settled by a payout the user recorded.
            replaced_by_recorded: List[str] = []
            _Q2 = Decimal("0.01")
            _Q4 = Decimal("0.0001")

            for holding in targets:
                currency = MARKET_CURRENCY[markets[holding.symbol]]
                rounds: List[Dict] = []
                for record in histories.get(holding.symbol, []) or []:
                    ex_date = self._dividend_date(record.get("ex_date") or record.get("date"))
                    if ex_date is None:
                        continue
                    try:
                        dps_d = Decimal(str(record.get("dps", record.get("amount", 0)) or 0))
                    except (InvalidOperation, ValueError, TypeError):
                        continue
                    if dps_d <= Decimal("0"):
                        continue
                    units_held = self._units_held_before(trade_rows, holding.symbol, ex_date)
                    if units_held <= _FLOAT_EPS:
                        continue
                    units_d = Decimal(str(units_held))

                    pay_date = self._dividend_date(record.get("pay_date")) or (ex_date + timedelta(days=21))
                    status = "received" if pay_date <= date_type.today() and ex_date <= date_type.today() else "upcoming"
                    record_currency = str(record.get("currency") or currency).upper()
                    tax_rate_d = resolve_dividend_withholding_rate(holding.dividend_withholding_rate, record_currency)
                    fx_rate_d = Decimal("1")
                    fx_source = "native"
                    if record_currency == "USD":
                        fx_rate_d, fx_source = self._dated_usd_fx(ex_date.isoformat(), fallback_fx)
                        if fx_rate_d is None:
                            raise ValueError(
                                f"ไม่มีอัตรา USDTHB สำหรับปันผล {holding.symbol} ex-date {ex_date.isoformat()} "
                                "และพอร์ตไม่มี fx_rates.USDTHB ที่ valid — กรุณาอัปเดต FX ก่อน sync"
                            )
                        if fx_source == "portfolio_current":
                            fx_estimated_rounds.append(f"{holding.symbol} {ex_date.isoformat()}")
                    gross_native_d = (units_d * dps_d).quantize(_Q4, rounding=ROUND_HALF_UP)
                    net_native_d = (gross_native_d * (Decimal("1") - tax_rate_d)).quantize(_Q4, rounding=ROUND_HALF_UP)
                    gross_thb_d = (gross_native_d * fx_rate_d).quantize(_Q2, rounding=ROUND_HALF_UP)
                    net_thb_d = (net_native_d * fx_rate_d).quantize(_Q2, rounding=ROUND_HALF_UP)
                    round_data = {
                        "symbol": holding.symbol,
                        "ex_date": ex_date.isoformat(),
                        "pay_date": pay_date.isoformat(),
                        "dps": float(dps_d.quantize(_Q4, rounding=ROUND_HALF_UP)),
                        "currency": record_currency,
                        "units_held": units_held,
                        "status": status,
                        "gross_native": float(gross_native_d),
                        "net_native": float(net_native_d),
                        "gross_thb": float(gross_thb_d),
                        "tax_rate": float(tax_rate_d),
                        "net_thb": float(net_thb_d),
                        "fx_rate": float(fx_rate_d.quantize(_Q4, rounding=ROUND_HALF_UP)),
                        "fx_source": fx_source,
                    }
                    rounds.append(round_data)

                # Payouts the user recorded (cash actually received) survive the sync and
                # replace the synced round they settle, so nothing is counted twice.
                recorded = [r for r in (holding.dividend_rounds or []) if is_recorded_dividend(r)]
                replaced = match_recorded_dividends(rounds, recorded)
                for idx in sorted(replaced):
                    replaced_by_recorded.append(f"{holding.symbol} {rounds[idx]['ex_date']}")
                rounds = [item for idx, item in enumerate(rounds) if idx not in replaced]
                for item in rounds:
                    item["origin"] = "synced"
                rounds.sort(key=lambda item: item["ex_date"], reverse=True)
                holding.dividend_rounds = sorted(
                    [*recorded, *(DividendRound(**item) for item in rounds)],
                    key=lambda r: r.ex_date,
                    reverse=True,
                )
                resum_holding_dividends(holding)
                holding.dividend_source = "synced"
                received = [r for r in holding.dividend_rounds if r.status == "received"]
                upcoming = [r for r in holding.dividend_rounds if r.status == "upcoming"]
                if rounds:
                    details[holding.symbol] = rounds
                total_rounds += len(holding.dividend_rounds)
                total_received_rounds += len(received)
                total_upcoming_rounds += len(upcoming)
                total_received_thb_d += Decimal(str(holding.accumulated_dividend_thb or 0))
                total_upcoming_thb_d += Decimal(str(holding.upcoming_dividend_thb or 0))

            total_received_thb = float(total_received_thb_d.quantize(_Q2, rounding=ROUND_HALF_UP))
            total_upcoming_thb = float(total_upcoming_thb_d.quantize(_Q2, rounding=ROUND_HALF_UP))
            resum_portfolio_dividends(state)
            recalc_all(state)
            uow.commit(state, LedgerChange(kind="unchanged"))

        return {
            "synced_symbols": len(details),
            "total_rounds": total_rounds,
            "total_received_rounds": total_received_rounds,
            "total_upcoming_rounds": total_upcoming_rounds,
            "total_dividend_thb": round(total_received_thb, _MONEY_DP),
            "total_upcoming_thb": round(total_upcoming_thb, _MONEY_DP),
            "skipped_manual": skipped_manual,
            "skipped_no_market": skipped_no_market,
            "fx_estimated_rounds": fx_estimated_rounds,
            "replaced_by_recorded": replaced_by_recorded,
            "details": details,
        }

    @staticmethod
    def _dividend_date(value) -> Optional[date_type]:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date_type):
            return value
        try:
            return datetime.fromisoformat(str(value)[:10]).date()
        except (TypeError, ValueError):
            return None

    @classmethod
    def _units_held_before(cls, rows: List[Dict], symbol: str, before: date_type) -> float:
        """Units held at the start of ``before`` (ex-date), ignoring voided rows and reversals."""
        units = Decimal("0")
        clean_symbol = symbol.strip().upper()
        timeline = []
        for row in active_trade_rows(rows):
            row_symbol = str(row.get("Symbol", row.get("symbol", ""))).strip().upper()
            if row_symbol != clean_symbol:
                continue
            trade_date = cls._dividend_date(row.get("Timestamp", row.get("timestamp")))
            if trade_date is None or trade_date >= before:
                continue
            try:
                quantity = Decimal(str(row.get("Units", row.get("units", 0)) or 0))
            except (TypeError, ValueError, InvalidOperation):
                continue
            if not quantity.is_finite():
                continue
            timeline.append((trade_date, str(row.get("Action", row.get("action", ""))).upper(), quantity))
        for _, action, quantity in sorted(timeline, key=lambda item: item[0]):
            if quantity <= 0:
                continue
            if action == "BUY":
                units += quantity
            elif action == "SELL":
                units = max(Decimal("0"), units - quantity)
        return float(units.quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP))
