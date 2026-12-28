"""PortfolioCashFlowService — Deposit/Withdraw, Record Income, FX, Dividends."""
from datetime import date as date_type, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import math
import json
import re
import uuid
from typing import Callable, Dict, List, Optional, Literal, Tuple

from tools.portfolio.domain.constants import (
    _CASH_SYMBOLS,
    _FLOAT_EPS,
    _MONEY_DP,
    CASH_THB_SYMBOL,
    CASH_USD_SYMBOL,
    HISTORY_ONLY_FLOW,
)
from tools.portfolio.domain.models import PortfolioState, Holding, DividendRound, IncomeRecord, _now_iso
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.events import SystemJournalEvent
from tools.portfolio.domain.mutation import PortfolioMutation
from tools.portfolio.domain.calculations import (
    active_trade_rows,
    apply_cash_delta,
    calc_holding_currency,
    dividend_counts_as_received,
    dividend_paid_on,
    is_listed_security,
    is_recorded_dividend,
    iso_year,
    MARKET_CURRENCY,
    match_recorded_dividends,
    recalc_all,
    recalc_dividends,
    resolve_dividend_withholding_rate,
    resolve_listing_market,
    resum_holding_dividends,
    seed_fx_if_missing,
)
from tools.portfolio.domain.errors import IncomeRecordNotFoundError, InsufficientCashError
from tools.portfolio.domain.validator import validate_not_future, validate_portfolio_id
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort
from tools.portfolio.ports.price_port import MarketPricePort
from tools.portfolio.ports.journal_port import TradeJournalPort
from tools.portfolio.ports.dividend_port import DividendHistoryPort
from . import _coop_dividends as coop_dividends
from ._mutation_commit import commit_mutation

# Exchange-listed US symbols (BRK.B included); keeps gold and fund codes out of ticker lookups.
_US_TICKER = re.compile(r"[A-Z]{1,5}([.-][A-Z]{1,2})?")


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


def _reopen_round(rnd: DividendRound) -> None:
    keep = Decimal("1") - Decimal(str(rnd.tax_rate))
    if rnd.coop_year is not None:
        rnd.pay_date = rnd.coop_year.pay_date
    rnd.status, rnd.origin, rnd.income_id = "upcoming", "synced", None
    rnd.net_native = float((Decimal(str(rnd.gross_native)) * keep).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
    rnd.net_thb = float((Decimal(str(rnd.gross_thb)) * keep).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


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
        history_only: bool = False,
    ) -> PortfolioState:
        """Record a deposit or withdrawal.

        Args:
            history_only: The money is already in today's figures, such as a deposit of an earlier year,
                so only the record is kept and cash stays as it is.
        """
        _, state = self._manage_cash_flow_internal(
            amount=amount,
            action=action,
            currency=currency,
            exchange_rate=exchange_rate,
            date=date,
            notes=notes,
            portfolio_id=portfolio_id,
            idempotency_key=idempotency_key,
            history_only=history_only,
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
        reverses: Optional[Dict] = None,
        history_only: bool = False,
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

        if history_only and not date:
            raise ValueError("รายการเก่าต้องระบุวันที่")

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
            **({"history_only": True} if history_only else {}),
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
        validate_not_future(date, _now_iso())
        occurred_at_utc = parsed_occurred.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

        fx_rate_decimal: Optional[Decimal] = Decimal("1") if currency == "THB" else None
        fx_source_id: Optional[str] = "CURRENCY_IDENTITY" if currency == "THB" else None
        if reverses is not None:
            # The opposite of an earlier entry: same rate, so the two cancel out in baht as well.
            original_fx = reverses["fx_rate_to_thb_decimal"]
            fx_rate_decimal = Decimal(original_fx) if original_fx is not None else None
            fx_source_id = reverses["fx_source_id"]
        elif currency == "USD":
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
                    # Today's rate says nothing about an old deposit
                    usable = ("historical",) if history_only else ("historical", "live")
                    if candidate.is_finite() and candidate > Decimal("0") and fetched_source in usable:
                        fx_rate_decimal = candidate
                        fx_source_id = f"market_price_provider:{fetched_source}"
                except Exception:
                    fx_rate_decimal = None
                if history_only and fx_rate_decimal is None:
                    raise ValueError(f"หาเรท USD/THB ของวันที่ {occurred_at_utc[:10]} ไม่ได้ กรุณากรอกเรทของวันนั้นเอง")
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
            if reverses is not None and not any(
                e["event_id"] == reverses["event_id"] for e in self._recorded_cash_flows(pid)
            ):
                raise ValueError("พอร์ตนี้ถูกรีเซ็ตไปแล้ว จึงยกเลิกรายการเดิมไม่ได้")
            if history_only:
                outcome = "รายการเก่า ไม่เปลี่ยนเงินสด"
            else:
                if currency == "USD" and fx_rate_decimal is not None:
                    seed_fx_if_missing(state, fx_rate_decimal)
                cash = _require_cash(state, currency)
                if action == "withdraw" and apply_cash_delta(cash.units, 0) < amount_decimal:
                    raise ValueError(
                        f"เงินสด {currency} ไม่พอ (ต้องการ {amount_float:,.2f} มี {cash.units:,.2f})"
                    )
                cash.units = apply_cash_delta(cash.units, amount_decimal if action == "deposit" else -amount_decimal)
                recalc_all(state)
                outcome = f"CASH_{currency} คงเหลือ: {cash.units:,.2f} {currency}"

            res_str = (
                f"[{action.upper()}] {currency} | "
                f"{'+' if action == 'deposit' else '-'}{amount_decimal:,.2f} {currency} | "
                f"{outcome}"
            )

            content = f"**[CASH FLOW NOTE]** {action.upper()} {amount_float:,.2f} {currency}"
            if history_only:
                content += f" ({outcome})"
            if notes and notes.strip():
                content += f" — {notes.strip()}"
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
                "occurred_on": str(date).strip()[:10] if date else _now_iso()[:10],
                "notes": str(notes or "").strip(),
                "reverses_event_id": reverses["event_id"] if reverses is not None else None,
                "flow_kind": HISTORY_ONLY_FLOW if history_only else "EXTERNAL_CONTRIBUTION",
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

    def _recorded_cash_flows(self, portfolio_id: str) -> List[Dict]:
        reader = getattr(self.repo, "cash_flow_events_since_reset", None)
        return reader(portfolio_id) if callable(reader) else []

    def list_cash_flows(self, portfolio_id: str = "default", limit: int = 200) -> List[Dict]:
        """Recorded deposits and withdrawals, newest first."""
        events = self._recorded_cash_flows(validate_portfolio_id(portfolio_id))
        undone = {e["payload"].get("reverses_event_id") for e in events}
        return [
            {
                "event_id": e["event_id"],
                "action": e["action"],
                "amount": abs(Decimal(e["amount_native_decimal"])),
                "currency": e["currency"],
                "date": e["payload"].get("occurred_on") or e["occurred_at_utc"][:10],
                "notes": e["payload"].get("notes") or "",
                "history_only": e["flow_kind"] == HISTORY_ONLY_FLOW,
                "reverses_event_id": e["payload"].get("reverses_event_id"),
                "can_undo": (
                    e["payload"].get("reverses_event_id") is None
                    and e["event_id"] not in undone
                    and e["payload"].get("trade_id") is None
                ),
                "with_trade": e["payload"].get("trade_id") is not None and e["event_id"] not in undone,
            }
            for e in reversed(events)
        ][:limit]

    def undo_cash_flow(self, event_id: str, portfolio_id: str = "default") -> PortfolioState:
        """Cancel a mistaken entry by recording its opposite; the original stays on record."""
        pid = validate_portfolio_id(portfolio_id)
        original = next((e for e in self._recorded_cash_flows(pid) if e["event_id"] == event_id), None)
        if original is None:
            raise ValueError("ไม่พบรายการฝาก/ถอนนี้")
        if original["payload"].get("reverses_event_id"):
            raise ValueError("รายการนี้เป็นการยกเลิกอยู่แล้ว จึงยกเลิกซ้ำไม่ได้")
        if original["payload"].get("trade_id"):
            raise ValueError("เงินฝากนี้บันทึกคู่กับการซื้อหุ้นสหกรณ์ ให้ยกเลิกที่รายการซื้อในประวัติซื้อขาย")
        _, state = self._manage_cash_flow_internal(
            amount=abs(Decimal(original["amount_native_decimal"])),
            action="withdraw" if original["action"] == "deposit" else "deposit",
            currency=original["currency"],
            notes=f"ยกเลิกรายการ {original['payload'].get('occurred_on') or original['occurred_at_utc'][:10]}",
            portfolio_id=pid,
            # One key per entry, so pressing twice cancels once.
            idempotency_key=f"undo-{event_id}",
            reverses=original,
            # What never moved cash must not move it on the way back
            history_only=original["flow_kind"] == HISTORY_ONLY_FLOW,
            date=original["payload"].get("occurred_on") if original["flow_kind"] == HISTORY_ONLY_FLOW else None,
        )
        return state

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
            sold_payer: Optional[Holding] = None
            coop_year = None
            if income_type == "Dividend":
                iso_year((date or _now_iso())[:10], "income_date")
                coop_year = coop_dividends.waiting_year(state, clean_src, (date or _now_iso())[:10])
            if clean_src and coop_year is None and _find_holding(state, clean_src) is None:
                sold_payer = self._sold_payer(uow.read_trade_log_locked(), clean_src, (date or _now_iso())[:10])
                if sold_payer is None:
                    raise ValueError(f"ไม่พบสินทรัพย์ '{source_symbol}' ในพอร์ต")

            amount_d = Decimal(str(amount_thb))
            cash = _require_cash(state, "THB")
            cash.units = (Decimal(str(cash.units)) + amount_d).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

            today = _now_iso()
            income_date = (date or today)[:10]
            iso_year(income_date, "income_date")  # rejects a malformed date before anything is saved
            validate_not_future(income_date, today)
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
            if coop_year is not None:
                coop_dividends.settle(coop_year, income_id, amount_d, income_date)
                payer = _find_holding(state, clean_src)
                if payer is not None and payer.dividend_source != "manual":
                    resum_holding_dividends(payer)
            elif income_type == "Dividend":
                h = sold_payer or _find_holding(state, clean_src)
                # Net cash actually received: it takes the place of the synced round it settles.
                new_round = self._recorded_dividend_round(state, h, income_id, amount_d, income_date)
                if sold_payer is None:
                    h.dividend_rounds = self._without_settled(h.dividend_rounds or [], new_round)
                    self._replace_recorded_round(h, income_id, new_round)
                else:
                    paid = [r for r in state.closed_dividend_rounds if r.symbol == clean_src]
                    others = [r for r in state.closed_dividend_rounds if r.symbol != clean_src]
                    state.closed_dividend_rounds = [*others, new_round, *self._without_settled(paid, new_round)]
            recalc_dividends(state, today)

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

            if record.cash_amount is not None:
                raise ValueError("ปันผลที่ยืนยันแล้วแก้ยอดไม่ได้ ให้ยกเลิกรายการแล้วยืนยันใหม่")

            old_amount = Decimal(str(record.amount_thb))
            new_amount = (Decimal(str(amount_thb)) if amount_thb is not None else old_amount).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            new_date = date[:10] if date else record.date
            new_notes = notes.strip() if notes is not None else record.notes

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
            iso_year(new_date, "date")
            if new_date != record.date:
                validate_not_future(new_date, _now_iso())
            cash.units = apply_cash_delta(cash.units, delta)

            updated = record.model_copy(update={"amount_thb": new_amount, "date": new_date, "notes": new_notes})
            state.income_records = [updated if r.income_id == clean_id else r for r in state.income_records]

            if record.income_type == "Dividend" and record.source_symbol:
                self._edit_recorded_round(state, record.source_symbol, clean_id, new_amount, new_date)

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

            confirmed = record.cash_amount is not None
            currency = record.cash_currency if confirmed else "THB"
            amount_d = Decimal(str(record.cash_amount if confirmed else record.amount_thb))
            cash = _require_cash(state, currency)
            if apply_cash_delta(cash.units, 0) < amount_d:
                raise InsufficientCashError(
                    f"เงินสด {currency} ไม่พอสำหรับหักคืนรายได้นี้ (ต้องการ {amount_d:,.2f}, มี {Decimal(str(cash.units)):,.2f})"
                    " — ฝากเงินหรือปรับยอดเงินสดก่อน"
                )
            cash_before = Decimal(str(cash.units))
            cash.units = apply_cash_delta(cash.units, -amount_d)

            state.income_records = [r for r in state.income_records if r.income_id != clean_id]

            if confirmed or coop_dividends.year_settled_by(state, record.source_symbol, clean_id):
                self._wait_for_dividend_again(state, clean_id)
            elif record.income_type == "Dividend" and record.source_symbol:
                h = _find_holding(state, record.source_symbol)
                if h is not None:
                    self._replace_recorded_round(h, clean_id, None)
                state.closed_dividend_rounds = [r for r in state.closed_dividend_rounds if r.income_id != clean_id]

            src_note = f" ({record.source_symbol})" if record.source_symbol else ""
            message = (
                f"**[INCOME DELETED - {record.income_type}{src_note}]** -{amount_d:,.2f} {currency}"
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

    def confirm_dividend(
        self,
        symbol: str,
        ex_date: str,
        amount: Optional[float] = None,
        already_in_cash: bool = False,
        portfolio_id: str = "default",
    ) -> PortfolioState:
        """Record that a dividend past its pay date arrived, in the currency it was paid in.

        ``amount`` is what really came in (default: the expected net). ``already_in_cash`` marks
        it received without adding to cash, for money the balance already includes.
        """
        clean_symbol, clean_ex = (symbol or "").strip().upper(), (ex_date or "").strip()[:10]
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            today = _now_iso()
            holding = _find_holding(state, clean_symbol)
            rnd = next(
                (
                    r
                    for r in [*(holding.dividend_rounds if holding else []), *state.closed_dividend_rounds]
                    if r.symbol == clean_symbol and r.ex_date[:10] == clean_ex and r.status == "upcoming"
                ),
                None,
            )
            if rnd is None:
                raise ValueError(f"ไม่พบปันผล {clean_symbol} (XD {clean_ex}) ที่รอยืนยัน")
            if dividend_paid_on(rnd) > today[:10]:
                raise ValueError(f"ปันผล {clean_symbol} ยังไม่ถึงวันจ่าย ({dividend_paid_on(rnd)})")

            native = Decimal(str(amount if amount is not None else rnd.net_native)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            if native <= 0:
                raise ValueError("ยอดที่ได้รับต้องมากกว่า 0")
            thb = (native * Decimal(str(rnd.fx_rate))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            added = Decimal("0.00") if already_in_cash else native
            cash = _require_cash(state, rnd.currency)
            cash.units = apply_cash_delta(cash.units, added)

            income_id = f"inc_{uuid.uuid4().hex[:12]}"
            state.income_records = [
                *(state.income_records or []),
                IncomeRecord(
                    income_id=income_id,
                    income_type="Dividend",
                    amount_thb=thb,
                    date=dividend_paid_on(rnd),
                    source_symbol=clean_symbol,
                    recorded_at=today,
                    cash_currency=rnd.currency,
                    cash_amount=added,
                ),
            ]
            rnd.status, rnd.origin, rnd.income_id = "received", "recorded", income_id
            rnd.net_native, rnd.net_thb = float(native), float(thb)
            if holding is not None and holding.dividend_source != "manual":
                resum_holding_dividends(holding)
            recalc_dividends(state, today)
            recalc_all(state)
            where = "อยู่ในเงินสดแล้ว" if already_in_cash else f"cash {Decimal(str(cash.units)):,.2f} {rnd.currency}"
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=LedgerChange(kind="unchanged"),
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="income_recorded",
                            message=f"**[INCOME NOTE - Dividend ({clean_symbol})]** +{native:,.2f} {rnd.currency} | {where}",
                            date_str=None,
                            metadata={"income_type": "Dividend", "source_symbol": clean_symbol, "income_id": income_id},
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )
            return state

    def set_coop_dividend_year(
        self, symbol: str, year_end: str, rate_percent: float, pay_date: str, portfolio_id: str = "default"
    ) -> PortfolioState:
        """Enter or change the dividend rate of one accounting year of cooperative shares."""
        def change(state: PortfolioState, clean_symbol: str, day: date_type) -> str:
            coop_dividends.set_year(
                state, clean_symbol, day, Decimal(str(rate_percent)), date_type.fromisoformat(pay_date),
                date_type.fromisoformat(_now_iso()[:10]),
            )
            return f"rate {rate_percent}% | pays {pay_date}"

        return self._change_coop_year(symbol, year_end, change, portfolio_id)

    def remove_coop_dividend_year(self, symbol: str, year_end: str, portfolio_id: str = "default") -> PortfolioState:
        """Take back an accounting year whose dividend has not been received."""
        def change(state: PortfolioState, clean_symbol: str, day: date_type) -> str:
            coop_dividends.remove_year(state, clean_symbol, day)
            return "removed"

        return self._change_coop_year(symbol, year_end, change, portfolio_id)

    def _change_coop_year(
        self, symbol: str, year_end: str, change: Callable[[PortfolioState, str, date_type], str], portfolio_id: str
    ) -> PortfolioState:
        clean_symbol = (symbol or "").strip().upper()
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            done = change(state, clean_symbol, date_type.fromisoformat(year_end))
            # A year may take over a dividend recorded before, which leaves the totals as they are
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=LedgerChange(kind="unchanged"),
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="coop_dividend_year",
                            message=f"**[COOP DIVIDEND {clean_symbol}]** year ended {year_end} | {done}",
                            date_str=None,
                            metadata={"symbol": clean_symbol, "year_end": year_end},
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )
            return state

    @staticmethod
    def _wait_for_dividend_again(state: PortfolioState, income_id: str) -> None:
        """Undo a confirmation: its round goes back to waiting, at the expected net."""
        for h in state.holdings:
            for rnd in h.dividend_rounds or []:
                if rnd.income_id == income_id:
                    _reopen_round(rnd)
                    if h.dividend_source != "manual":
                        resum_holding_dividends(h)
        for rnd in state.closed_dividend_rounds:
            if rnd.income_id == income_id:
                _reopen_round(rnd)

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

    def _edit_recorded_round(
        self, state: PortfolioState, symbol: str, income_id: str, amount_d: Decimal, income_date: str
    ) -> None:
        """Rebuild the round of an edited income, wherever it is: on the holding or among sold shares'."""
        coop_year = coop_dividends.year_settled_by(state, symbol, income_id)
        if coop_year is not None:
            coop_dividends.settle(coop_year, income_id, amount_d, income_date)
            payer = _find_holding(state, symbol)
            if payer is not None and payer.dividend_source != "manual":
                resum_holding_dividends(payer)
            return
        sold = next((r for r in state.closed_dividend_rounds if r.income_id == income_id), None)
        if sold is None:
            h = _find_holding(state, symbol)
            if h is not None:
                self._replace_recorded_round(
                    h, income_id, self._recorded_dividend_round(state, h, income_id, amount_d, income_date)
                )
            return
        # The holding is gone, so its units and currency come from the round being corrected.
        cost = {"avg_cost_usd": 0} if sold.currency == "USD" else {"avg_cost_thb": 0}
        payer = Holding(symbol=symbol, asset_type="Stock", units=sold.units_held, **cost)
        edited = self._recorded_dividend_round(state, payer, income_id, amount_d, income_date)
        state.closed_dividend_rounds = [edited if r is sold else r for r in state.closed_dividend_rounds]

    @classmethod
    def _sold_payer(cls, rows: List[Dict], symbol: str, paid_on: str) -> Optional[Holding]:
        """A stand-in for a holding since sold, as it was before ``paid_on``; None if never traded."""
        trades = [r for r in active_trade_rows(rows) if str(r.get("Symbol") or "").strip().upper() == symbol]
        if not trades:
            return None
        in_usd = str(trades[-1].get("Currency") or "").strip().upper() == "USD"
        cost = {"avg_cost_usd": 0} if in_usd else {"avg_cost_thb": 0}
        paid_day = cls._dividend_date(paid_on)
        units = cls._units_held_before(rows, symbol, paid_day) if paid_day else 0.0
        return Holding(symbol=symbol, asset_type="Stock", units=units, **cost)

    @staticmethod
    def _without_settled(rounds: List[DividendRound], recorded: DividendRound) -> List[DividendRound]:
        """``rounds`` less the synced one ``recorded`` settles, so the payout is not counted twice."""
        synced = [r for r in rounds if not is_recorded_dividend(r)]
        settled = [synced[idx] for idx in match_recorded_dividends(synced, [recorded])]
        return [r for r in rounds if not any(r is s for s in settled)]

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
        """Fetch dividend history through the port and persist derived totals atomically.

        The network is asked before the portfolio is locked, so a trade or a confirmation is never
        kept waiting; the rounds are then built from the portfolio as it is once locked.
        """
        if self.dividend_provider is None:
            raise RuntimeError("Dividend history provider is not configured")

        pid = validate_portfolio_id(portfolio_id)
        before = self.repo.load_state(pid)
        rows_before = self.repo.read_trade_log(pid)
        asked = {
            **{h.symbol: market for h in self._dividend_candidates(before) if (market := resolve_listing_market(h))},
            **self._sold_security_markets(before, rows_before),
        }
        histories = self.dividend_provider.fetch_dividend_history(list(asked), markets=asked) if asked else {}
        fx_by_date = self._usd_fx_for(before, rows_before, histories, asked)

        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            candidates = self._dividend_candidates(state)
            markets = {h.symbol: resolve_listing_market(h) for h in candidates}
            targets = [h for h in candidates if markets[h.symbol] is not None]
            skipped_no_market = [h.symbol for h in candidates if markets[h.symbol] is None]
            skipped_manual = [
                holding.symbol
                for holding in state.holdings
                if holding.asset_type not in ("Cash", "PVD") and not holding.symbol.upper().startswith("PVD_") and holding.dividend_source == "manual"
            ]
            trade_rows = uow.read_trade_log_locked()
            sold_markets = self._sold_security_markets(state, trade_rows)
            lookups = {**{h.symbol: markets[h.symbol] for h in targets}, **sold_markets}
            if not lookups:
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
                    "fetch_failed": [],
                    "details": {},
                }

            portfolio_fx = state.fx_rates.get("USDTHB")
            fallback_fx = portfolio_fx if portfolio_fx and portfolio_fx > 0 else None
            details: Dict[str, List[Dict]] = {}
            # USD rounds valued at the portfolio's current rate (no dated market FX found).
            fx_estimated_rounds: List[str] = []
            # "SYMBOL ex-date" of synced rounds settled by a payout the user recorded.
            replaced_by_recorded: List[str] = []
            fetch_failed: List[str] = []
            synced: List[DividendRound] = []

            def rebuild(symbol: str, current: List[DividendRound], withholding) -> Optional[List[DividendRound]]:
                """The symbol's rounds from its history, or None to keep ``current`` as it is."""
                history = histories.get(symbol)
                if history is None or (not history and any(not is_recorded_dividend(r) for r in current)):
                    # Paid dividends do not disappear, so an empty answer is a failed one too.
                    fetch_failed.append(symbol)
                    return None
                rounds = self._dividend_rounds_from_history(
                    symbol, MARKET_CURRENCY[lookups[symbol]], withholding, history, trade_rows, fallback_fx,
                    fx_by_date,
                )
                # Payouts the user recorded (cash actually received) survive the sync and
                # replace the synced round they settle, so nothing is counted twice.
                recorded = [r for r in current if is_recorded_dividend(r)]
                replaced = match_recorded_dividends(rounds, recorded)
                replaced_by_recorded.extend(f"{symbol} {rounds[idx]['ex_date']}" for idx in sorted(replaced))
                rounds = [item for idx, item in enumerate(rounds) if idx not in replaced]
                rounds.sort(key=lambda item: item["ex_date"], reverse=True)
                fx_estimated_rounds.extend(
                    f"{symbol} {item['ex_date']}" for item in rounds if item["fx_source"] == "portfolio_current"
                )
                if rounds:
                    details[symbol] = rounds
                merged = [*recorded, *(DividendRound(**item) for item in rounds)]
                merged.sort(key=lambda r: r.ex_date, reverse=True)
                synced.extend(merged)
                return merged

            sold_rounds: Dict[str, List[DividendRound]] = {}
            for rnd in state.closed_dividend_rounds:
                sold_rounds.setdefault(rnd.symbol, []).append(rnd)

            for holding in targets:
                # Shares bought back: the ledger covers both periods, so the rounds move back here.
                earlier = sold_rounds.get(holding.symbol, [])
                rounds = rebuild(
                    holding.symbol, [*earlier, *(holding.dividend_rounds or [])], holding.dividend_withholding_rate
                )
                if rounds is None:
                    continue
                sold_rounds.pop(holding.symbol, None)
                holding.dividend_rounds = rounds
                resum_holding_dividends(holding)
                holding.dividend_source = "synced"
            for symbol in sold_markets:
                rounds = rebuild(symbol, sold_rounds.get(symbol, []), None)
                if rounds is not None:
                    sold_rounds[symbol] = rounds
            state.closed_dividend_rounds = [rnd for rounds in sold_rounds.values() for rnd in rounds]

            recalc_all(state)
            uow.commit(state, LedgerChange(kind="unchanged"))

        received = [r for r in synced if r.status == "received"]
        upcoming = [r for r in synced if r.status == "upcoming"]
        return {
            "synced_symbols": len(details),
            "total_rounds": len(synced),
            "total_received_rounds": len(received),
            "total_upcoming_rounds": len(upcoming),
            "total_dividend_thb": round(float(sum(Decimal(str(r.net_thb)) for r in received)), _MONEY_DP),
            "total_upcoming_thb": round(float(sum(Decimal(str(r.net_thb)) for r in upcoming)), _MONEY_DP),
            "skipped_manual": skipped_manual,
            "skipped_no_market": skipped_no_market,
            "fx_estimated_rounds": fx_estimated_rounds,
            "replaced_by_recorded": replaced_by_recorded,
            "fetch_failed": fetch_failed,
            "details": details,
        }

    @staticmethod
    def _dividend_candidates(state: PortfolioState) -> List[Holding]:
        """Only exchange-listed securities have a market dividend feed; funds, gold,
        cash and PVD are never looked up by ticker."""
        return [
            h for h in state.holdings
            if is_listed_security(h) and h.status == "active" and h.dividend_source != "manual"
        ]

    def _usd_fx_for(
        self, state: PortfolioState, trade_rows: List[Dict], histories: Dict[str, List[Dict]], markets: Dict[str, str]
    ) -> Dict[str, Tuple[Decimal, str]]:
        """Ex-date -> dated USDTHB of the payouts in ``histories``, as far as it is known.

        A past day's rate does not change, so one already saved is used again: looking it up every
        day would be slow, and a failed lookup would replace it with today's rate.
        """
        saved = {
            r.ex_date: (Decimal(str(r.fx_rate)), r.fx_source)
            for r in [*(r for h in state.holdings for r in h.dividend_rounds or []), *state.closed_dividend_rounds]
            if r.currency == "USD" and r.fx_source in ("historical", "live") and not is_recorded_dividend(r)
        }
        rates = {day: rate for day, rate in saved.items() if rate[1] == "historical"}
        for symbol, history in histories.items():
            for record in history or []:
                ex_date = self._dividend_date(record.get("ex_date") or record.get("date"))
                currency = str(record.get("currency") or MARKET_CURRENCY[markets[symbol]]).upper()
                if ex_date is None or currency != "USD" or ex_date.isoformat() in rates:
                    continue
                if self._units_held_before(trade_rows, symbol, ex_date) <= _FLOAT_EPS:
                    continue
                day = ex_date.isoformat()
                rate, source = self._dated_usd_fx(day, None)
                if rate is not None:
                    rates[day] = (rate, source)
                elif day in saved:
                    rates[day] = saved[day]
        return rates

    @staticmethod
    def _sold_security_markets(state: PortfolioState, trade_rows: List[Dict]) -> Dict[str, str]:
        """Symbol -> exchange of securities traded before but no longer held.

        Only what is certain: symbols that already have rounds, and USD trades in a US ticker.
        A THB trade alone does not tell a Thai stock from a fund.
        """
        held = {h.symbol.upper() for h in state.holdings}
        market_of = {currency: market for market, currency in MARKET_CURRENCY.items()}
        found = {
            r.symbol: market_of.get(r.currency) for r in state.closed_dividend_rounds
            if not is_recorded_dividend(r) and r.coop_year is None
        }
        for row in active_trade_rows(trade_rows):
            symbol = str(row.get("Symbol") or "").strip().upper()
            if str(row.get("Currency") or "").strip().upper() == "USD" and _US_TICKER.fullmatch(symbol):
                found.setdefault(symbol, "US")
        return {symbol: market for symbol, market in found.items() if market and symbol not in held}

    def _dividend_rounds_from_history(
        self, symbol: str, currency: str, withholding, history: List[Dict], trade_rows: List[Dict], fallback_fx,
        fx_by_date: Dict[str, Tuple[Decimal, str]],
    ) -> List[Dict]:
        """Value each payout in ``history`` at the units the ledger shows before its ex-date."""
        _Q2 = Decimal("0.01")
        _Q4 = Decimal("0.0001")
        rounds: List[Dict] = []
        for record in history:
            ex_date = self._dividend_date(record.get("ex_date") or record.get("date"))
            if ex_date is None:
                continue
            try:
                dps_d = Decimal(str(record.get("dps", record.get("amount", 0)) or 0))
            except (InvalidOperation, ValueError, TypeError):
                continue
            if dps_d <= Decimal("0"):
                continue
            units_held = self._units_held_before(trade_rows, symbol, ex_date)
            if units_held <= _FLOAT_EPS:
                continue
            units_d = Decimal(str(units_held))

            pay_date = self._dividend_date(record.get("pay_date")) or (ex_date + timedelta(days=21))
            today = date_type.today()
            paid = ex_date <= today and dividend_counts_as_received(pay_date.isoformat(), today.isoformat())
            status = "received" if paid else "upcoming"
            record_currency = str(record.get("currency") or currency).upper()
            tax_rate_d = resolve_dividend_withholding_rate(withholding, record_currency)
            fx_rate_d = Decimal("1")
            fx_source = "native"
            if record_currency == "USD":
                fx_rate_d, fx_source = fx_by_date.get(ex_date.isoformat(), (None, "unavailable"))
                if fx_rate_d is None and fallback_fx is not None:
                    fx_rate_d, fx_source = Decimal(str(fallback_fx)), "portfolio_current"
                if fx_rate_d is None:
                    raise ValueError(
                        f"ไม่มีอัตรา USDTHB สำหรับปันผล {symbol} ex-date {ex_date.isoformat()} "
                        "และพอร์ตไม่มี fx_rates.USDTHB ที่ valid — กรุณาอัปเดต FX ก่อน sync"
                    )
            gross_native_d = (units_d * dps_d).quantize(_Q4, rounding=ROUND_HALF_UP)
            net_native_d = (gross_native_d * (Decimal("1") - tax_rate_d)).quantize(_Q4, rounding=ROUND_HALF_UP)
            gross_thb_d = (gross_native_d * fx_rate_d).quantize(_Q2, rounding=ROUND_HALF_UP)
            net_thb_d = (net_native_d * fx_rate_d).quantize(_Q2, rounding=ROUND_HALF_UP)
            rounds.append({
                "symbol": symbol,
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
                "origin": "synced",
            })
        return rounds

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
