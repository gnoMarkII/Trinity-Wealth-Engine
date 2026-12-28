import time
import uuid
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Optional, Dict, List

from core.logger import get_logger
from core.portfolio.security_identity import is_coop
from tools.portfolio.domain.constants import _DEC_EPS, _FLOAT_EPS, _MONEY_DP
from tools.portfolio.domain.models import PortfolioState, Holding, _now_iso
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.events import SystemJournalEvent
from tools.portfolio.domain.mutation import PortfolioMutation
from tools.portfolio.domain.trade_rows import units_text, with_lowercase_copies
from tools.portfolio.domain.calculations import (
    active_trade_rows,
    replay_symbol_ledger,
    apply_cash_delta,
    assert_ledger_backs_holding,
    close_holding,
    compute_realized_pnl_ytd,
    recalc_all,
    validate_reconciliation_invariant,
    value_coop_at_last_purchase,
)
from tools.portfolio.domain.models import MONEY_QUANTUM, quantize_decimal, to_decimal
from tools.portfolio.domain.validator import validate_not_future, validate_portfolio_id
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort
from tools.portfolio.ports.journal_port import TradeJournalPort
from ._mutation_commit import commit_mutation
from ._paid_in import paid_in_changes

log = get_logger(__name__)


def _row_decimal(row: Dict[str, Any], key: str) -> Decimal:
    """Read a numeric ledger field (TitleCase or snake_case key) as Decimal; blank/invalid -> 0."""
    raw = row.get(key, row.get(key.lower()))
    try:
        val = Decimal(str(raw).replace(",", "").strip()) if raw not in (None, "") else Decimal("0")
    except (InvalidOperation, ValueError):
        return Decimal("0")
    return val if val.is_finite() else Decimal("0")


def _find_holding(state: PortfolioState, symbol: str):
    return next((h for h in state.holdings if h.symbol == symbol), None)


def _require_cash(state: PortfolioState, currency: str):
    from tools.portfolio.domain.constants import CASH_THB_SYMBOL, CASH_USD_SYMBOL
    sym = CASH_THB_SYMBOL if currency == "THB" else CASH_USD_SYMBOL
    cash = _find_holding(state, sym)
    if cash is None:
        cash = Holding(symbol=sym, asset_type="Cash", units=0.0, market_value_thb=0.0)
        state.holdings.append(cash)
    return cash


class PortfolioLedgerService:
    """Handles Trade Log reads, edit/delete transaction with PnL replay."""

    def __init__(
        self,
        repo: PortfolioRepositoryPort,
        journal_provider: Optional[TradeJournalPort] = None,
    ) -> None:
        self.repo = repo
        self.journal_provider = journal_provider

    # ------------------------------------------------------------------
    # Trade Log Read
    # ------------------------------------------------------------------

    def get_structured_trades_log(self, portfolio_id: str = "default", symbol: Optional[str] = None):
        return self.repo.read_trade_log(portfolio_id, symbol=symbol)

    @staticmethod
    def compute_transactions_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Buy/sell/realized P&L totals of the trades in effect (voided trades and their reversals out)."""
        q2 = Decimal("0.01")
        zero = Decimal("0")

        def _dec(val: Any) -> Decimal:
            if val is None or isinstance(val, bool) or val == "":
                return zero
            try:
                d = val if isinstance(val, Decimal) else Decimal(str(val))
                return d if d.is_finite() else zero
            except (InvalidOperation, ValueError, TypeError):
                return zero

        total_buy_count = 0
        total_sell_count = 0
        total_buy_thb = zero
        total_sell_thb = zero
        total_realized_pnl_thb = zero

        for r in active_trade_rows([with_lowercase_copies(row) for row in rows]):
            action = str(r.get("action") or "").strip().upper()
            cost_d = _dec(r.get("cost_thb"))
            raw_pnl = r.get("realized_pnl_thb")
            has_pnl = raw_pnl is not None and raw_pnl != ""
            pnl_d = _dec(raw_pnl) if has_pnl else zero

            if action == "BUY":
                total_buy_count += 1
                total_buy_thb += cost_d
            elif action == "SELL":
                total_sell_count += 1
                total_sell_thb += cost_d + pnl_d
            if has_pnl:
                total_realized_pnl_thb += pnl_d

        return {
            "total_buy_count": total_buy_count,
            "total_sell_count": total_sell_count,
            "total_buy_thb": float(total_buy_thb.quantize(q2, rounding=ROUND_HALF_UP)),
            "total_sell_thb": float(total_sell_thb.quantize(q2, rounding=ROUND_HALF_UP)),
            "total_realized_pnl_thb": float(total_realized_pnl_thb.quantize(q2, rounding=ROUND_HALF_UP)),
        }

    def update_trade_note(self, tx_id: str, notes: str, portfolio_id: str = "default") -> Dict:
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            rows = uow.read_trade_log_locked()
            found = False
            updated_row: Dict = {}
            raw_notes = (notes or "").strip()
            clean_notes = "'" + raw_notes if raw_notes and raw_notes[0] in ("=", "+", "-", "@", "\t", "\r") else raw_notes
            for r in rows:
                if r.get("Transaction_ID") == tx_id or r.get("transaction_id") == tx_id:
                    r["Notes"] = clean_notes
                    found = True
                    updated_row = with_lowercase_copies(r)
                    break
            if not found:
                raise ValueError(f"ไม่พบ transaction id '{tx_id}'")
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=LedgerChange(kind="replace_all", rows=rows, tx_id=tx_id),
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="trade_note_updated",
                            message=f"**[TRADE NOTE UPDATED]** {tx_id}",
                            metadata={"transaction_id": tx_id},
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )
            return updated_row

    # ------------------------------------------------------------------
    # Edit Transaction
    # ------------------------------------------------------------------

    def edit_transaction(
        self,
        tx_id: str,
        timestamp: Optional[str] = None,
        units: Optional[float] = None,
        price: Optional[float] = None,
        fx_rate: Optional[float] = None,
        notes: Optional[str] = None,
        adjust_cash: bool = True,
        portfolio_id: str = "default",
    ) -> PortfolioState:
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            rows = uow.read_trade_log_locked()
            target_row = next(
                (r for r in rows if r.get("Transaction_ID") == tx_id or r.get("transaction_id") == tx_id),
                None,
            )
            if not target_row:
                raise ValueError(f"ไม่พบ transaction id '{tx_id}'")

            if str(target_row.get("Action") or target_row.get("action") or "").upper() == "PVD_SNAPSHOT":
                raise ValueError("PVD snapshot transactions are immutable; import a newer statement instead")

            # Check if this is a Dime import and caller is attempting to edit economic fields
            is_dime = str(target_row.get("Source") or "").strip().upper() == "DIME"
            if is_dime and any(x is not None for x in (timestamp, units, price, fx_rate)):
                raise ValueError(
                    "รายการที่นำเข้าจาก Dime ไม่สามารถแก้ไขตัวเลขได้โดยตรง "
                    "หากต้องการแก้ไขให้ทำการ Void รายการนี้แล้วนำเข้าฉบับใหม่ (อนุญาตเฉพาะแก้ไข Notes เท่านั้น)"
                )

            # The form sends every field. Only what differs is an edit: rebuilding Net from an unchanged
            # units x price would move cash by the broker's rounding.
            if timestamp is not None:
                timestamp = timestamp.replace("T", " ")  # as rows are stored; "T" sorts after a space
                if timestamp == str(target_row.get("Timestamp") or target_row.get("timestamp") or "").replace("T", " "):
                    timestamp = None
            if units is not None and to_decimal(units) == _row_decimal(target_row, "Units"):
                units = None
            if price is not None and to_decimal(price) == _row_decimal(target_row, "Price"):
                price = None
            if fx_rate is not None and to_decimal(fx_rate) == _row_decimal(target_row, "FX_Rate"):
                fx_rate = None
            validate_not_future(timestamp, _now_iso())

            sym = target_row.get("Symbol") or target_row.get("symbol")
            ccy = target_row.get("Currency") or target_row.get("currency") or "THB"
            # A notes-only edit has no economic effect: never rebuild the holding for it.
            economic_change = any(x is not None for x in (timestamp, units, price, fx_rate))
            if economic_change:
                # Checked on the pre-edit rows (target_row is mutated in place below).
                assert_ledger_backs_holding(
                    [r for r in rows if (r.get("Symbol") or r.get("symbol")) == sym],
                    sym,
                    ccy,
                    _find_holding(state, sym),
                )

            old_units_d = _row_decimal(target_row, "Units")
            old_price_d = _row_decimal(target_row, "Price")
            old_net_raw = target_row.get("Net_Amount", target_row.get("net_amount"))
            old_net_d = (
                _row_decimal(target_row, "Net_Amount")
                if str(old_net_raw or "").strip()
                else quantize_decimal(old_units_d * old_price_d, MONEY_QUANTUM)
            )
            action = str(target_row.get("Action") or target_row.get("action") or "BUY").upper()

            changed_fields = []
            if timestamp is not None:
                target_row["Timestamp"] = timestamp
                changed_fields.append("timestamp")
            if units is not None:
                target_row["Units"] = units_text(units)
                changed_fields.append("units")
            if price is not None:
                # Keep full precision (fractional US shares / fund NAV carry 4+ decimals).
                target_row["Price"] = f"{Decimal(str(price)):f}"
                changed_fields.append("price")
            if fx_rate is not None:
                target_row["FX_Rate"] = f"{fx_rate:.4f}"
                changed_fields.append("fx_rate")
            if notes is not None:
                target_row["Notes"] = notes
                changed_fields.append("notes")

            new_net_d = old_net_d
            if units is not None or price is not None:
                new_units_d = _row_decimal(target_row, "Units")
                new_price_d = _row_decimal(target_row, "Price")
                new_gross_d = quantize_decimal(new_units_d * new_price_d, MONEY_QUANTUM)
                # Fees are a fact of the original confirmation: keep them and rebuild
                # Net = Gross +/- Fees so the reconciliation invariant still holds.
                fees_d = quantize_decimal(
                    _row_decimal(target_row, "Commission")
                    + _row_decimal(target_row, "VAT")
                    + _row_decimal(target_row, "Other_Fees"),
                    MONEY_QUANTUM,
                )
                if action == "SELL":
                    new_net_d = quantize_decimal(new_gross_d - fees_d, MONEY_QUANTUM)
                else:
                    new_net_d = quantize_decimal(new_gross_d + fees_d, MONEY_QUANTUM)
                if action in ("BUY", "SELL"):
                    ok, reason = validate_reconciliation_invariant(
                        new_units_d, new_price_d, new_gross_d, fees_d, new_net_d, action
                    )
                    if not ok:
                        raise ValueError(f"แก้ไขรายการไม่ผ่านการตรวจ reconciliation: {reason}")
                if target_row.get("Net_Amount") is not None or target_row.get("net_amount") is not None:
                    target_row["Net_Amount"] = f"{new_net_d:f}"
                if target_row.get("Gross_Amount") is not None or target_row.get("gross_amount") is not None:
                    target_row["Gross_Amount"] = f"{new_gross_d:f}"

            if economic_change:
                sym_rows = [r for r in rows if (r.get("Symbol") or r.get("symbol")) == sym]
                updated_sym_rows, final_units, final_avg, total_realized, final_cost_thb = replay_symbol_ledger(sym_rows, sym, ccy)
                row_map = {r.get("Transaction_ID") or r.get("transaction_id"): r for r in updated_sym_rows}
                new_rows = [row_map.get(r.get("Transaction_ID") or r.get("transaction_id"), r) for r in rows]
            else:
                new_rows = list(rows)

            # A row that never moved cash (Cash_Adjusted == "NO") must not move it on edit either,
            # mirroring void_transaction.
            row_moved_cash = str(target_row.get("Cash_Adjusted") or "YES").strip().upper() == "YES"
            if adjust_cash and row_moved_cash:
                cash = _require_cash(state, ccy)
                # Cash moved by Net_Amount originally, so adjust by the change in Net.
                if action == "BUY":
                    cash.units = apply_cash_delta(cash.units, -(new_net_d - old_net_d))
                elif action == "SELL":
                    cash.units = apply_cash_delta(cash.units, new_net_d - old_net_d)

            h = _find_holding(state, sym)
            if economic_change and final_units > _FLOAT_EPS:
                if h is None:
                    h = Holding(symbol=sym, asset_type=target_row.get("Asset_Type") or "Stock", units=final_units)
                    state.holdings.append(h)
                h.units = final_units
                h.status = "active"
                h.archived_at = None
                if ccy == "USD":
                    h.avg_cost_usd = final_avg
                    h.cost_basis_thb = final_cost_thb
                else:
                    h.avg_cost_thb = final_avg
                if h.dividend_source == "synced":
                    h.dividend_source = None
                if is_coop(h.asset_type):
                    value_coop_at_last_purchase(h, new_rows)
            elif economic_change and h:
                close_holding(state, sym)

            state.summary.total_realized_profit_ytd = compute_realized_pnl_ytd(new_rows, _now_iso())
            recalc_all(state)
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=LedgerChange(kind="replace_all", rows=new_rows, tx_id=tx_id),
                    durable_events=(
                        paid_in_changes(self.repo, pid, rows, lambda trade_id: trade_id == tx_id, corrected=target_row)
                        if economic_change else []
                    ),
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="transaction_edited",
                            message=f"**[TRANSACTION EDITED]** {sym} ({tx_id})",
                            metadata={"transaction_id": tx_id, "symbol": sym, "fields": changed_fields},
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )
            return state

    # ------------------------------------------------------------------
    # Full re-replay (methodology migrations, e.g. C1/C2 THB cost basis)
    # ------------------------------------------------------------------

    def replay_currency_symbols(
        self, currency: str = "USD", portfolio_id: str = "default", dry_run: bool = True
    ) -> List[Dict[str, Any]]:
        """Re-replay every symbol of ``currency`` with the current replay rules.

        Rewrites Cost_THB / Realized_PnL_THB / Realized_FX_PnL_THB on ledger rows and the
        holdings' units / avg cost / THB cost basis, then re-sums YTD and recalculates.
        Refuses to run if a replay disagrees with a stored holding's units (data must be
        reconciled first). With ``dry_run`` nothing is written.

        Returns one dict per symbol with before/after realized and THB cost basis.
        """
        pid = validate_portfolio_id(portfolio_id)
        ccy = currency.strip().upper()
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            rows = uow.read_trade_log_locked()
            symbols = sorted({
                str(r.get("Symbol") or "").strip().upper()
                for r in rows
                if str(r.get("Currency") or "").strip().upper() == ccy and str(r.get("Symbol") or "").strip()
            })
            report: List[Dict[str, Any]] = []
            new_rows = list(rows)
            for sym in symbols:
                sym_rows = [r for r in new_rows if str(r.get("Symbol") or "").strip().upper() == sym]
                before_realized = sum((_row_decimal(r, "Realized_PnL_THB") for r in sym_rows), Decimal("0"))
                updated, final_units, final_avg, total_realized, final_cost_thb = replay_symbol_ledger(sym_rows, sym, ccy)
                h = _find_holding(state, sym)
                held = to_decimal(h.units if h is not None and h.status == "active" else 0)
                if abs(to_decimal(final_units) - held) > _DEC_EPS:
                    raise ValueError(
                        f"replay of {sym} gives {final_units:g} units but the holding has {held:g} — reconcile first"
                    )
                row_map = {r.get("Transaction_ID"): r for r in updated}
                new_rows = [row_map.get(r.get("Transaction_ID"), r) for r in new_rows]
                if h is not None and final_units > _FLOAT_EPS:
                    before_cost = h.cost_basis_thb
                    if ccy == "USD":
                        h.avg_cost_usd = final_avg
                        h.cost_basis_thb = final_cost_thb
                    else:
                        h.avg_cost_thb = final_avg
                else:
                    before_cost = None
                report.append({
                    "symbol": sym,
                    "units": final_units,
                    "realized_before_thb": float(before_realized),
                    "realized_after_thb": total_realized,
                    "cost_basis_thb_before": before_cost,
                    "cost_basis_thb_after": final_cost_thb if final_units > _FLOAT_EPS else None,
                })
            if dry_run or not symbols:
                return report

            state.summary.total_realized_profit_ytd = compute_realized_pnl_ytd(new_rows, _now_iso())
            recalc_all(state)
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=LedgerChange(kind="replace_all", rows=new_rows, tx_id=f"replay_{ccy.lower()}"),
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="ledger_replayed",
                            message=f"**[LEDGER REPLAY]** {ccy} | {len(symbols)} symbols | THB cost basis at historical FX",
                            metadata={"currency": ccy, "symbols": symbols},
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )
            return report

    # ------------------------------------------------------------------
    # Void Transaction (Idempotent Non-Destructive Reversal)
    # ------------------------------------------------------------------

    def void_transaction(
        self, tx_id: str, portfolio_id: str = "default", adjust_cash: Optional[bool] = None
    ) -> PortfolioState:
        """Non-destructive idempotent void/reversal strictly mirroring original transaction."""
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            rows = uow.read_trade_log_locked()
            target_row = next(
                (r for r in rows if (r.get("Transaction_ID") or r.get("transaction_id")) == tx_id),
                None,
            )
            if not target_row:
                raise ValueError(f"ไม่พบ transaction id '{tx_id}'")

            if str(target_row.get("Action") or target_row.get("action") or "").upper() == "PVD_SNAPSHOT":
                raise ValueError("PVD snapshot transactions cannot be voided; import a newer statement instead")

            action = str(target_row.get("Action") or target_row.get("action") or "BUY").upper()
            rel_tx_id = str(target_row.get("Related_Transaction_ID") or target_row.get("related_transaction_id") or "")

            # 1. Guard against voiding an existing reversal row
            if action.startswith("VOID_") or action == "REVERSAL" or rel_tx_id:
                raise ValueError("ไม่สามารถยกเลิกรายการที่เป็น Reversal หรือ Void ได้")

            # 2. Idempotency check: Has this transaction already been voided?
            existing_reversal = next(
                (r for r in rows if str(r.get("Related_Transaction_ID") or r.get("related_transaction_id") or "") == tx_id),
                None,
            )
            if existing_reversal:
                log.info(
                    "Transaction %s already voided by reversal %s. Idempotent return.",
                    tx_id,
                    existing_reversal.get("Transaction_ID"),
                )
                return state

            # 3. Strict Mirror Invariant: Reversal strictly mirrors target_row["Cash_Adjusted"]
            # Ignore any caller adjust_cash override to maintain ledger consistency
            effective_cash_adjusted = str(target_row.get("Cash_Adjusted") or "YES").strip().upper() == "YES"

            sym = target_row.get("Symbol") or target_row.get("symbol")
            ccy = target_row.get("Currency") or target_row.get("currency") or "THB"
            assert_ledger_backs_holding(
                [r for r in rows if (r.get("Symbol") or r.get("symbol")) == sym],
                sym,
                ccy,
                _find_holding(state, sym),
            )

            # Determine net cash amount to reverse
            net_amt_raw = target_row.get("Net_Amount")
            if net_amt_raw is not None and str(net_amt_raw).strip() != "":
                try:
                    net_cash_amount = float(Decimal(str(net_amt_raw)))
                except Exception:
                    units_val = float(target_row.get("Units") or 0)
                    price_val = float(target_row.get("Price") or 0)
                    net_cash_amount = units_val * price_val
            else:
                units_val = float(target_row.get("Units") or 0)
                price_val = float(target_row.get("Price") or 0)
                net_cash_amount = units_val * price_val

            if effective_cash_adjusted:
                cash = _require_cash(state, ccy)
                if action == "BUY":
                    cash.units = apply_cash_delta(cash.units, net_cash_amount)
                elif action == "SELL":
                    cash.units = apply_cash_delta(cash.units, -net_cash_amount)

            # 4. Create Reversal Row mirroring economic fields
            rev_tx_id = f"tx_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
            reversal_action = f"VOID_{action}"
            now_str = _now_iso().replace("T", " ")

            reversal_row = dict(target_row)
            reversal_row.update({
                "Transaction_ID": rev_tx_id,
                "Timestamp": now_str,
                "Action": reversal_action,
                "Related_Transaction_ID": tx_id,
                "Cost_THB": "0.00",
                "Realized_PnL_THB": "0.00",
                "Notes": f"[VOID] Reversal of {tx_id}" + (f" | {target_row.get('Notes')}" if target_row.get('Notes') else ""),
                "Cash_Adjusted": "YES" if effective_cash_adjusted else "NO",
            })

            new_rows = list(rows) + [reversal_row]

            sym_rows = [r for r in new_rows if (r.get("Symbol") or r.get("symbol")) == sym]
            updated_sym_rows, final_units, final_avg, total_realized, final_cost_thb = replay_symbol_ledger(sym_rows, sym, ccy)

            row_map = {r.get("Transaction_ID") or r.get("transaction_id"): r for r in updated_sym_rows}
            final_rows = [row_map.get(r.get("Transaction_ID") or r.get("transaction_id"), r) for r in new_rows]

            h = _find_holding(state, sym)
            if final_units > _FLOAT_EPS:
                if h is None:
                    h = Holding(symbol=sym, asset_type=target_row.get("Asset_Type") or "Stock", units=final_units)
                    state.holdings.append(h)
                h.units = final_units
                h.status = "active"
                h.archived_at = None
                if ccy == "USD":
                    h.avg_cost_usd = final_avg
                    h.cost_basis_thb = final_cost_thb
                else:
                    h.avg_cost_thb = final_avg
                if h.dividend_source == "synced":
                    h.dividend_source = None
                if is_coop(h.asset_type):
                    value_coop_at_last_purchase(h, final_rows)
            else:
                if h:
                    # Voiding the only trades means the units, and their dividends, never existed.
                    still_traded = any((r.get("Symbol") or r.get("symbol")) == sym for r in active_trade_rows(final_rows))
                    close_holding(state, sym, keep_dividends=still_traded)

            state.summary.total_realized_profit_ytd = compute_realized_pnl_ytd(final_rows, _now_iso())
            recalc_all(state)

            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=LedgerChange(kind="replace_all", rows=final_rows, tx_id=rev_tx_id),
                    durable_events=paid_in_changes(self.repo, pid, rows, lambda trade_id: trade_id == tx_id),
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="transaction_voided",
                            message=f"**[TRANSACTION VOIDED]** {sym} ({tx_id}) reversed by {rev_tx_id}",
                            metadata={"transaction_id": tx_id, "reversal_id": rev_tx_id, "symbol": sym},
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )
            return state

    # ------------------------------------------------------------------
    # Delete Transaction (Retired Hard Delete -> Delegates to void_transaction)
    # ------------------------------------------------------------------

    def delete_transaction(
        self, tx_id: str, adjust_cash: bool = True, portfolio_id: str = "default"
    ) -> PortfolioState:
        """Retires hard delete and delegates to void_transaction (preserving audit trail)."""
        return self.void_transaction(tx_id=tx_id, portfolio_id=portfolio_id)
