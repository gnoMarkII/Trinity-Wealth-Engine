"""Batch Trade Import Service (Hexagonal Architecture).

Coordinates ingestion of TradeImportItem batches into the authoritative ledger and portfolio state
under an atomic Unit of Work. Enforces SHA-256 fingerprint deduplication, intra-batch checks,
and cash adjustment by Net_Amount.
"""
import time
import uuid
from decimal import Decimal
from typing import List, Optional, Set, Tuple

from core.logger import get_logger
from tools.portfolio.domain.calculations import (
    replay_symbol_ledger,
    apply_cash_delta,
    assert_ledger_backs_holding,
    close_holding,
    compute_realized_pnl_ytd,
    extract_active_ledger_identities,
    recalc_all,
    seed_fx_if_missing,
)
from tools.portfolio.domain.constants import _FLOAT_EPS, _MONEY_DP
from tools.portfolio.domain.errors import TradeDuplicateError, TradeReconciliationError
from tools.portfolio.domain.events import SystemJournalEvent
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.models import PortfolioState, Holding, TradeImportItem, _now_iso
from tools.portfolio.domain.mutation import PortfolioMutation
from tools.portfolio.domain.validator import validate_portfolio_id
from tools.portfolio.ports.journal_port import TradeJournalPort
from tools.portfolio.ports.price_port import MarketPricePort
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort
from ._mutation_commit import commit_mutation

log = get_logger(__name__)


def _find_holding(state: PortfolioState, symbol: str) -> Optional[Holding]:
    return next((h for h in state.holdings if h.symbol == symbol), None)


def _require_cash(state: PortfolioState, currency: str) -> Holding:
    cash_sym = f"CASH_{currency.upper()}"
    h = _find_holding(state, cash_sym)
    if not h:
        h = Holding(symbol=cash_sym, asset_type="Cash", units=0.0, market_value_thb=0.0)
        state.holdings.append(h)
    return h


def _known_trades(existing_rows: List[dict]) -> Tuple[dict, set[tuple], Set[str]]:
    """Trades already in the ledger, by order, by the old natural key and by fingerprint. Voided ones do not count."""
    # 1. Map existing active transactions by (Confirmation_No, Order_ID)
    # Voided transactions and reversal records are excluded so deleted/voided trades can be re-imported
    existing_identity_map = extract_active_ledger_identities(existing_rows)

    voided_target_ids = {
        str(r.get("Related_Transaction_ID") or "").strip()
        for r in existing_rows
        if str(r.get("Action") or "").strip().upper().startswith("VOID_") and r.get("Related_Transaction_ID")
    }

    # Legacy natural key map for active rows migrated from old ledgers without Order_ID
    legacy_existing_keys = {
        (
            str(r.get("Confirmation_No") or "").strip(),
            str(r.get("Symbol") or "").strip().upper(),
            str(r.get("Action") or "").strip().upper(),
            str(r.get("Units") or "").strip(),
            str(r.get("Price") or "").strip(),
            str(r.get("Timestamp") or "")[:10].strip(),
        )
        for r in existing_rows
        if r.get("Confirmation_No")
        and not str(r.get("Order_ID") or "").strip()
        and not str(r.get("Action") or "").strip().upper().startswith("VOID_")
        and str(r.get("Transaction_ID") or "").strip() not in voided_target_ids
    }

    existing_fps = {
        str(r.get("Fingerprint") or "").strip()
        for r in existing_rows
        if r.get("Fingerprint")
        and not str(r.get("Action") or "").strip().upper().startswith("VOID_")
        and str(r.get("Transaction_ID") or "").strip() not in voided_target_ids
    }
    return existing_identity_map, legacy_existing_keys, existing_fps


def _find_new_items(
    items: List[TradeImportItem], existing_identity_map: dict, legacy_existing_keys: set[tuple],
    existing_fps: Set[str],
) -> List[TradeImportItem]:
    """Leave out what is known already; the same order with other figures is an error."""
    # 2. Check for intra-batch duplicates and conflicts
    batch_identity_map: dict = {}
    batch_fps: Set[str] = set()
    valid_items: List[TradeImportItem] = []

    for item in items:
        c_no = item.confirmation_no.strip()
        o_id = (item.order_id or "").strip()

        if not o_id and item.source.upper() in ("DIME", "WEALTHX"):
            src_label = "WealthX" if item.source.upper() == "WEALTHX" else "Dime"
            raise ValueError(f"รายการ {item.symbol} ขาด Order ID ไม่สามารถระบุตัวตนของธุรกรรมได้ (ห้ามใช้ fallback line_index สำหรับ {src_label})")

        identity_key = (c_no, o_id) if o_id else None

        # Intra-batch conflict and deduplication
        if identity_key and identity_key in batch_identity_map:
            prev = batch_identity_map[identity_key]
            # Check for financial conflict on identical order ID
            if (
                prev.symbol.strip().upper() != item.symbol.strip().upper()
                or prev.action.strip().upper() != item.action.strip().upper()
                or prev.units != item.units
                or prev.price != item.price
                or prev.net_amount != item.net_amount
                or prev.fees.commission != item.fees.commission
            ):
                raise TradeReconciliationError(
                    f"ตรวจพบ Conflict: มีคำสั่งซื้อขายซ้ำกันในเอกสาร (Confirmation: {c_no}, Order: {o_id}) แต่มียอดเงินหรือค่าธรรมเนียมขัดแย้งกัน"
                )
            # Exact duplicate across emails -> consolidate safely
            log.info("Consolidating intra-batch duplicate trade %s (Conf: %s, Order: %s)", item.symbol, c_no, o_id)
            continue

        # Cross-check against existing ledger rows
        if identity_key and identity_key in existing_identity_map:
            ex = existing_identity_map[identity_key]
            ex_sym = str(ex.get("Symbol") or "").strip().upper()
            ex_act = str(ex.get("Action") or "").strip().upper()
            ex_units = str(ex.get("Units") or "").strip()
            ex_price = str(ex.get("Price") or "").strip()
            ex_net = str(ex.get("Net_Amount") or "").strip()

            if (
                ex_sym != item.symbol.strip().upper()
                or ex_act != item.action.strip().upper()
                or (ex_units and ex_units != f"{item.units:g}")
                or (ex_price and float(ex_price) != float(item.price))
                or (ex_net and float(ex_net) != float(item.net_amount))
            ):
                raise TradeReconciliationError(
                    f"ตรวจพบ Conflict กับ Ledger เดิม: คำสั่งซื้อขาย (Confirmation: {c_no}, Order: {o_id}) มีใน Ledger แล้วแต่ตัวเลขขัดแย้งกัน"
                )
            log.info("Skipping already imported identical trade %s (Conf: %s, Order: %s)", item.symbol, c_no, o_id)
            continue

        # Check if fingerprint or legacy natural key already present
        if item.fingerprint in existing_fps:
            log.info("Skipping already imported item %s (Conf: %s, FP: %s)", item.symbol, item.confirmation_no, item.fingerprint)
            continue

        legacy_k = (
            c_no,
            item.symbol.strip().upper(),
            item.action.strip().upper(),
            str(item.units).strip(),
            str(item.price).strip(),
            item.trade_date[:10].strip(),
        )
        if not o_id and legacy_k in legacy_existing_keys:
            log.info("Skipping already imported legacy item %s (Conf: %s)", item.symbol, item.confirmation_no)
            continue

        if identity_key:
            batch_identity_map[identity_key] = item
        batch_fps.add(item.fingerprint)
        valid_items.append(item)
    return valid_items


def _book_items(state: PortfolioState, valid_items: List[TradeImportItem]) -> Tuple[List[dict], Set[str]]:
    """One ledger row per trade, and its money out of or into the cash."""
    new_ledger_rows = []
    touched_symbols: Set[str] = set()

    for item in valid_items:
        tx_id = f"tx_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
        ts_str = f"{item.trade_date} 12:00:00" if len(item.trade_date) <= 10 else item.trade_date
        clean_sym = item.symbol.strip().upper()
        touched_symbols.add(clean_sym)

        price_str = f"{item.price:f}".rstrip("0").rstrip(".") if "." in f"{item.price:f}" else f"{item.price:f}"
        row_dict = {
            "Transaction_ID": tx_id,
            "Timestamp": ts_str,
            "Symbol": clean_sym,
            "Action": item.action.upper(),
            "Units": f"{item.units:g}",
            "Price": price_str,
            "Currency": item.currency.upper(),
            "FX_Rate": f"{item.exchange_rate:.4f}" if item.exchange_rate else "",
            "Cost_THB": "",
            "Realized_PnL_THB": "",
            "Notes": f"{item.source} confirmation {item.confirmation_no}" if item.source else f"Confirmation {item.confirmation_no}",
            "Gross_Amount": f"{item.gross_amount:.2f}",
            "Commission": f"{item.fees.commission:.2f}",
            "VAT": f"{item.fees.vat:.2f}",
            "Other_Fees": f"{item.fees.other_fees:.2f}",
            "Net_Amount": f"{item.net_amount:.2f}",
            "Fee_Currency": item.fees.fee_currency.upper(),
            "Confirmation_No": item.confirmation_no,
            "Order_ID": item.order_id or "",
            "Settlement_Date": item.settlement_date or "",
            "Source": item.source,
            "Fingerprint": item.fingerprint,
            "Cash_Adjusted": "YES" if item.cash_adjusted else "NO",
            "Related_Transaction_ID": "",
        }
        new_ledger_rows.append(row_dict)

        # Cash adjustment by Net_Amount (incorporating fees)
        if item.cash_adjusted:
            cash = _require_cash(state, item.currency)
            net_cash = Decimal(str(item.net_amount))
            if item.action.upper() == "BUY":
                cash.units = apply_cash_delta(cash.units, -net_cash)
            elif item.action.upper() == "SELL":
                cash.units = apply_cash_delta(cash.units, net_cash)
    return new_ledger_rows, touched_symbols


def _rebuild_holdings(
    state: PortfolioState, valid_items: List[TradeImportItem], touched_symbols: Set[str],
    all_ledger_rows: List[dict],
) -> List[dict]:
    """Work every touched symbol out again from its rows."""
    # Replay all trades for touched symbols
    for sym in touched_symbols:
        sym_rows = [r for r in all_ledger_rows if (r.get("Symbol") or r.get("symbol")) == sym]
        ccy = sym_rows[0].get("Currency") or sym_rows[0].get("currency") or "THB"
        updated_sym_rows, final_units, final_avg, total_realized, final_cost_thb = replay_symbol_ledger(sym_rows, sym, ccy)

        # Update row map
        row_map = {r.get("Transaction_ID") or r.get("transaction_id"): r for r in updated_sym_rows}
        all_ledger_rows = [row_map.get(r.get("Transaction_ID") or r.get("transaction_id"), r) for r in all_ledger_rows]

        h = _find_holding(state, sym)
        item_asset_type = next((getattr(it, "asset_type", None) for it in valid_items if it.symbol.strip().upper() == sym and getattr(it, "asset_type", None)), None)
        if not item_asset_type:
            c_no = sym_rows[0].get("Confirmation_No") or sym_rows[0].get("confirmation_no") or ""
            if str(c_no).startswith("DIMEMF"):
                item_asset_type = "Fund"
            else:
                item_asset_type = "Stock"

        if final_units > _FLOAT_EPS:
            if h is None:
                h = Holding(symbol=sym, asset_type=item_asset_type, units=final_units)
                state.holdings.append(h)
            h.units = final_units
            h.status = "active"
            h.archived_at = None
            if ccy == "USD":
                h.avg_cost_usd = final_avg
                h.cost_basis_thb = final_cost_thb
            else:
                h.avg_cost_thb = final_avg
        else:
            if h:
                close_holding(state, sym)
    return all_ledger_rows


class BatchTradeImportService:
    """Service for batch-importing external trades into the authoritative ledger."""

    def __init__(
        self,
        repo: PortfolioRepositoryPort,
        journal: Optional[TradeJournalPort] = None,
        journal_provider: Optional[TradeJournalPort] = None,
        price_provider: Optional[MarketPricePort] = None,
    ):
        self.repo = repo
        self.journal = journal or journal_provider
        self.journal_provider = self.journal
        self.price_provider = price_provider

    def _ensure_usd_exchange_rates(self, items: List[TradeImportItem]) -> None:
        """Fail closed: every USD trade must carry a market USD/THB rate for its trade date.

        Items without ``exchange_rate`` (e.g. ARR Gold confirmations) get the historical
        rate from the price provider; a provider "fallback" rate is never accepted.
        """
        missing: List[str] = []
        for item in items:
            if item.currency.upper() != "USD" or (item.exchange_rate is not None and item.exchange_rate > 0):
                continue
            rate: Optional[Decimal] = None
            if self.price_provider is not None:
                try:
                    raw, source = self.price_provider.fetch_fx_rate(date_str=item.trade_date[:10], fallback_rate=None)
                    if source in ("historical", "live") and raw and raw > 0:
                        rate = Decimal(str(raw))
                except Exception as exc:
                    log.warning("[FX FETCH FAILED] | %s %s | %s", item.symbol, item.trade_date[:10], exc)
            if rate is None:
                missing.append(f"{item.symbol} {item.action} {item.trade_date[:10]}")
            else:
                item.exchange_rate = rate
        if missing:
            raise ValueError(
                "ไม่พบอัตรา USDTHB ย้อนหลังสำหรับรายการ USD: " + ", ".join(missing)
                + " — ลองใหม่ภายหลังหรือระบุ exchange_rate ในรายการ"
            )



    def execute_batch_import(
        self,
        items: List[TradeImportItem],
        portfolio_id: str = "default",
    ) -> PortfolioState:
        """Atomic batch import with Order-ID identity verification, conflict detection, and deduplication."""
        pid = validate_portfolio_id(portfolio_id)
        if not items:
            return self.repo.load_state(pid)
        if any(item.action == "PVD_SNAPSHOT" or item.asset_type == "PVD" for item in items):
            raise ValueError("PVD snapshot ต้อง commit ผ่าน PvdSyncService เท่านั้น")

        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            existing_rows = uow.read_trade_log_locked()

            existing_identity_map, legacy_existing_keys, existing_fps = _known_trades(existing_rows)
            valid_items = _find_new_items(items, existing_identity_map, legacy_existing_keys, existing_fps)

            if not valid_items:
                log.info("All %d items in batch are duplicates or already imported.", len(items))
                return state

            self._ensure_usd_exchange_rates(valid_items)
            usd_items = [it for it in valid_items if it.currency.upper() == "USD" and it.exchange_rate]
            if usd_items:
                # New portfolio: start from the most recent real trade rate (never a default).
                latest = max(usd_items, key=lambda it: str(it.trade_date))
                seed_fx_if_missing(state, latest.exchange_rate)

            # Touched symbols are rebuilt purely from the ledger below: refuse when the
            # existing ledger does not already explain the held units (manual holdings).
            for (batch_sym, batch_ccy) in sorted({(it.symbol.strip().upper(), it.currency.upper()) for it in valid_items}):
                assert_ledger_backs_holding(
                    [r for r in existing_rows if (r.get("Symbol") or r.get("symbol")) == batch_sym],
                    batch_sym,
                    batch_ccy,
                    _find_holding(state, batch_sym),
                )

            new_ledger_rows, touched_symbols = _book_items(state, valid_items)

            all_ledger_rows = list(existing_rows) + new_ledger_rows

            all_ledger_rows = _rebuild_holdings(state, valid_items, touched_symbols, all_ledger_rows)

            state.summary.total_realized_profit_ytd = compute_realized_pnl_ytd(all_ledger_rows, _now_iso())
            recalc_all(state)

            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=LedgerChange(kind="replace_all", rows=all_ledger_rows),
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="batch_trades_imported",
                            message=f"**[DIME BATCH IMPORT]** Successfully imported {len(valid_items)} trades",
                            metadata={"count": len(valid_items), "symbols": list(touched_symbols)},
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )
            return state
