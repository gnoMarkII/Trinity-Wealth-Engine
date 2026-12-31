"""PortfolioTradingService — Buy/Sell, Batch Import, Holding Edits, FX/Price Sync."""
import json
import time
import uuid
from datetime import datetime
from typing import Optional, List, Dict, Set, Tuple, Literal, Union

from decimal import Decimal
from core.market_calendar import BANGKOK_TZ
from core.portfolio.security_identity import COOP_ASSET_TYPE, is_coop
from tools.portfolio.domain.constants import (
    CASH_THB_SYMBOL,
    CASH_USD_SYMBOL,
    _CASH_SYMBOLS,
    _DEC_EPS,
    _FLOAT_EPS,
    _MONEY_DP,
)
from tools.portfolio.domain.models import (
    PortfolioState,
    Holding,
    _now_iso,
    MONEY_QUANTUM,
    quantize_decimal,
    to_decimal,
)
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.events import SystemJournalEvent
from tools.portfolio.domain.mutation import PortfolioMutation
from tools.portfolio.domain.trade_rows import units_text
from tools.portfolio.domain.calculations import (
    active_trade_rows,
    calc_weighted_avg_cost,
    calc_realized_pnl,
    apply_cash_delta,
    close_holding,
    compute_realized_pnl_ytd,
    is_listed_security,
    recalc_all,
    resum_holding_dividends,
    seed_fx_if_missing,
    replay_symbol_ledger,
    value_coop_at_last_purchase,
)
from tools.portfolio.domain.validator import validate_not_future, validate_portfolio_id
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort
from tools.portfolio.ports.price_port import MarketPricePort
from tools.portfolio.ports.journal_port import TradeJournalPort
from tools.market.portfolio_action_engine import (
    PortfolioActionVerdict,
    build_action_portfolio_state,
    compute_portfolio_action,
)
from schemas.micro_quant_schemas import DeterministicScorecard, QuantSignals
from schemas.portfolio_policy_schemas import PortfolioPolicy
from ._mutation_commit import commit_mutation
from ._paid_in import paid_in_changes, paid_in_event


def _find_holding(state: PortfolioState, symbol: str) -> Optional[Holding]:
    return next((h for h in state.holdings if h.symbol == symbol), None)


def _type_to_trade(
    symbol: str, requested: str, action: str, currency: str, holding: Optional[Holding], rows: List[Dict]
) -> str:
    """The asset type a trade is recorded with.

    Cooperative shares are kept apart from everything else under the same name: their price and results
    are worked out differently, over the whole ledger of the symbol.
    """
    if is_coop(requested):
        requested = COOP_ASSET_TYPE
    if holding is not None and holding.status == "active":
        if is_coop(requested) and not is_coop(holding.asset_type):
            raise ValueError(f"{symbol} มีในพอร์ตแล้วเป็นประเภท {holding.asset_type} ให้ใช้ชื่ออื่นสำหรับหุ้นสหกรณ์")
        requested = holding.asset_type
    elif action == "buy" and any(
        str(r.get("Symbol") or "").strip().upper() == symbol and is_coop(r.get("Asset_Type")) != is_coop(requested)
        for r in active_trade_rows(rows)
    ):
        raise ValueError(f"ชื่อ {symbol} เคยใช้กับสินทรัพย์ประเภทอื่นในประวัติซื้อขาย ให้ใช้ชื่ออื่น")
    if is_coop(requested) and currency != "THB":
        raise ValueError("หุ้นสหกรณ์ใช้เงินบาทเท่านั้น")
    return requested


def _require_cash(state: PortfolioState, currency: Literal["THB", "USD"] = "THB") -> Holding:
    sym = CASH_THB_SYMBOL if currency == "THB" else CASH_USD_SYMBOL
    cash = _find_holding(state, sym)
    if cash is None:
        cash = Holding(symbol=sym, asset_type="Cash", units=0.0, market_value_thb=0.0)
        state.holdings.append(cash)
    return cash


def _new_ledger_row(
    asset_type: str, action: str, units: float, price: float, currency: str, notes: str, paid_outside_cash: bool,
    clean_sym: str, trade_fx: float, cost_native: Decimal, tx_id: str, ts_str: str,
) -> Dict:
    gross_str = f"{quantize_decimal(cost_native, MONEY_QUANTUM):f}"
    net_str = gross_str
    price_str = f"{Decimal(str(price)):f}" if "." in str(price) else f"{price:.2f}"

    ledger_row: Dict = {
        "Transaction_ID": tx_id,
        "Timestamp": ts_str,
        "Symbol": clean_sym,
        "Action": action.upper(),
        "Units": units_text(units),
        "Price": price_str,
        "Currency": currency,
        "FX_Rate": f"{trade_fx:.4f}" if currency == "USD" else "",
        "Cost_THB": "",
        "Realized_PnL_THB": "",
        "Notes": notes or "",
        "Gross_Amount": gross_str,
        "Commission": "0.00",
        "VAT": "0.00",
        "Other_Fees": "0.00",
        "Net_Amount": net_str,
        "Fee_Currency": currency,
        "Confirmation_No": "",
        "Settlement_Date": "",
        "Source": "MANUAL",
        "Fingerprint": "",
        "Cash_Adjusted": "NO" if paid_outside_cash else "YES",
        "Related_Transaction_ID": "",
        "Asset_Type": asset_type,
    }
    return ledger_row


def _buy(
    asset_type: str, units: float, price: float, currency: str, bucket_id: Optional[str], paid_outside_cash: bool,
    clean_sym: str, state: PortfolioState, trade_fx: float, cash: Holding, cost_native: Decimal,
    total_cost_native: float, fx_rate_for_log: float, ts_str: str, ledger_row: Dict, holding: Optional[Holding],
) -> str:
    """Pay for it, open or enlarge the holding, and say what was done."""
    if holding is not None and holding.status == "active":
        holding_ccy = "USD" if (holding.avg_cost_usd is not None and holding.avg_cost_usd > 0) else "THB"
        if currency == "USD" and holding_ccy == "THB":
            raise ValueError(f"สินทรัพย์ {clean_sym} เป็นสินทรัพย์ THB อยู่แล้ว ไม่สามารถซื้อด้วย USD ได้")
        if currency == "THB" and holding_ccy == "USD":
            raise ValueError(f"สินทรัพย์ {clean_sym} มีสกุลเงินเป็น USD อยู่แล้ว ไม่สามารถทำรายการด้วย THB ได้")

    if not paid_outside_cash:
        if quantize_decimal(cash.units, MONEY_QUANTUM) < quantize_decimal(cost_native, MONEY_QUANTUM):
            raise ValueError(f"Insufficient cash in CASH_{currency} (required: {total_cost_native:,.2f}, available: {cash.units:,.2f})")
        cash.units = apply_cash_delta(cash.units, -quantize_decimal(cost_native, MONEY_QUANTUM))
    cost_thb = quantize_decimal(cost_native * Decimal(str(fx_rate_for_log)), MONEY_QUANTUM)
    ledger_row["Cost_THB"] = f"{cost_thb:.2f}"

    if holding is None or holding.status == "archived":
        if holding is None:
            holding = Holding(
                symbol=clean_sym,
                asset_type=asset_type,
                units=0.0,
                bucket_id=bucket_id,
            )
            state.holdings.append(holding)
        else:
            holding.status = "active"
            holding.archived_at = None
            holding.units = 0.0
            holding.price_as_of = None  # the price from before it was sold no longer counts

        if currency == "USD":
            holding.avg_cost_usd = price
            holding.current_price_usd = price
            holding.current_price_thb = round(price * trade_fx, _MONEY_DP)
        else:
            global_fx = state.fx_rates.get("USDTHB") or 0.0
            holding.avg_cost_thb = price
            holding.current_price_thb = price
            holding.current_price_usd = round(price / global_fx, _MONEY_DP) if global_fx > 0 else None

    old_units = holding.units
    old_cost = (holding.avg_cost_usd if currency == "USD" else holding.avg_cost_thb) or 0.0
    new_avg = calc_weighted_avg_cost(old_units, old_cost, units, price)
    holding.units = to_decimal(holding.units) + to_decimal(units)

    # A trade entered late must not replace a market price from after it
    trade_day = ts_str[:10]
    if currency == "USD":
        holding.avg_cost_usd = new_avg
    else:
        holding.avg_cost_thb = new_avg
    if holding.price_as_of is None or trade_day >= holding.price_as_of:
        if currency == "USD":
            holding.current_price_usd = price
        else:
            holding.current_price_thb = price
        holding.price_as_of = trade_day

    curr_prefix = "$" if currency == "USD" else "฿"
    avg_text = f" (Avg cost updated to {curr_prefix}{new_avg:,.2f})" if old_units > _FLOAT_EPS else ""
    res_str = f"[BUY] {clean_sym} {units_text(units)} units @ {curr_prefix}{price:,.2f}{avg_text} | CASH_{currency} คงเหลือ: {cash.units:,.2f} {currency}"
    return res_str


def _sell(
    units: float, price: float, currency: str, clean_sym: str, state: PortfolioState, cash: Holding,
    cost_native: Decimal, fx_rate_for_log: float, ledger_row: Dict, holding: Optional[Holding],
) -> str:
    """Take the money in, make the holding smaller or close it, and say what was done."""
    if holding is None or holding.status == "archived" or holding.units <= _FLOAT_EPS:
        raise ValueError(f"สินทรัพย์ {clean_sym} ไม่มีในพอร์ต หรือจำนวนหน่วยเป็น 0")

    holding_ccy = "USD" if (holding.avg_cost_usd is not None and holding.avg_cost_usd > 0) else "THB"
    if currency == "USD" and holding_ccy == "THB":
        raise ValueError(f"สินทรัพย์ {clean_sym} มี cost เป็น THB ไม่สามารถขายด้วย USD ได้")
    if currency == "THB" and holding_ccy == "USD":
        raise ValueError(f"สินทรัพย์ {clean_sym} มี cost เป็น USD ไม่สามารถขายด้วย THB ได้")

    if to_decimal(units) > holding.units + _DEC_EPS:
        raise ValueError(f"{clean_sym} มีไม่พอขาย (ต้องการขาย {units_text(units)} หน่วย มีอยู่ {units_text(holding.units)} หน่วย)")

    cash.units = apply_cash_delta(cash.units, quantize_decimal(cost_native, MONEY_QUANTUM))
    avg_cost = (holding.avg_cost_usd if currency == "USD" else holding.avg_cost_thb) or 0.0
    realized_pnl = calc_realized_pnl(avg_cost, units, price, fx_rate=fx_rate_for_log)
    cost_basis_thb = quantize_decimal(
        to_decimal(avg_cost) * to_decimal(units) * to_decimal(fx_rate_for_log), MONEY_QUANTUM
    )

    ledger_row["Cost_THB"] = f"{cost_basis_thb:.2f}"
    ledger_row["Realized_PnL_THB"] = f"{realized_pnl:.2f}"

    holding.units = max(Decimal("0"), holding.units - to_decimal(units))
    if holding.units <= _FLOAT_EPS:
        close_holding(state, clean_sym)

    sign = "+" if realized_pnl >= 0 else ""
    res_str = f"[SELL] {clean_sym} {units_text(units)} units @ {price:,.2f} {currency} | Realized P/L: {sign}{realized_pnl:,.2f} {currency} | CASH_{currency} คงเหลือ: {cash.units:,.2f} {currency}"
    return res_str


def _compare_with_ledger(
    currency: str, clean_sym: str, existing_rows: List[Dict], ts_str: str, pre_trade_units: float,
) -> Tuple[bool, bool]:
    """Whether a later row of the symbol exists, and whether the rows explain the units held."""
    # A trade dated before any existing row of the same symbol changes the
    # chronological avg cost / realized P/L of later rows: replay the symbol.
    # USD trades always replay so the holding's THB cost basis (historical FX)
    # and a SELL's FX-inclusive realized P/L come from one code path (C1/C2).
    is_out_of_order = any(
        str(r.get("Symbol") or r.get("symbol") or "").strip().upper() == clean_sym
        and str(r.get("Timestamp") or r.get("timestamp") or "") > ts_str
        for r in existing_rows
    )
    sym_existing = [
        r for r in existing_rows
        if str(r.get("Symbol") or r.get("symbol") or "").strip().upper() == clean_sym
    ]
    # Replay only when the ledger fully backs the pre-trade holding; holdings from
    # manual import/correction or pre-ledger history would otherwise be overwritten
    # (or deleted) by a ledger-only replay. Those keep the incremental path and are
    # valued at current FX (cost_basis_thb=None -> CURRENT_FX flag).
    try:
        _, ledger_units, *_ = replay_symbol_ledger(
            [dict(r) for r in sym_existing], clean_sym, currency
        )
        ledger_backed = abs(to_decimal(ledger_units) - to_decimal(pre_trade_units)) <= _DEC_EPS
    except ValueError:
        ledger_backed = False
    return is_out_of_order, ledger_backed


def _replay_symbol(
    action: str, units: float, price: float, currency: str, clean_sym: str, state: PortfolioState,
    existing_rows: List[Dict], cash: Holding, tx_id: str, ledger_row: Dict, res_str, is_out_of_order: bool,
) -> Tuple[List[Dict], Dict, str, LedgerChange]:
    """Work the symbol out again from its rows, this trade included."""
    all_rows = list(existing_rows) + [ledger_row]
    sym_rows = [
        r for r in all_rows
        if str(r.get("Symbol") or r.get("symbol") or "").strip().upper() == clean_sym
    ]
    updated_sym_rows, final_units, final_avg, _, final_cost_thb = replay_symbol_ledger(sym_rows, clean_sym, currency)
    row_map = {r.get("Transaction_ID") or r.get("transaction_id"): r for r in updated_sym_rows}
    all_rows = [row_map.get(r.get("Transaction_ID") or r.get("transaction_id"), r) for r in all_rows]
    ledger_row = row_map[tx_id]
    holding = _find_holding(state, clean_sym)
    if final_units > _FLOAT_EPS:
        if holding is not None:
            holding.units = final_units
            if currency == "USD":
                holding.avg_cost_usd = final_avg
                holding.cost_basis_thb = final_cost_thb
            else:
                holding.avg_cost_thb = final_avg
    elif holding is not None:
        close_holding(state, clean_sym)
    replay_tag = " (backdated, replayed)" if is_out_of_order else ""
    if action == "buy":
        curr_prefix = "$" if currency == "USD" else "฿"
        avg_text = (
            f" (Avg cost updated to {curr_prefix}{final_avg:,.2f})" if final_units > units + _FLOAT_EPS else ""
        )
        res_str = (
            f"[BUY] {clean_sym} {units_text(units)} units @ {curr_prefix}{price:,.2f}{replay_tag}{avg_text} | "
            f"CASH_{currency} คงเหลือ: {cash.units:,.2f} {currency}"
        )
    if action == "sell":
        replayed_pnl = float(ledger_row.get("Realized_PnL_THB") or 0.0)
        fx_part = str(ledger_row.get("Realized_FX_PnL_THB") or "").strip()
        fx_text = f" (FX {float(fx_part):+,.2f})" if fx_part else ""
        sign = "+" if replayed_pnl >= 0 else ""
        res_str = (
            f"[SELL] {clean_sym} {units_text(units)} units @ {price:,.2f} {currency}{replay_tag} | "
            f"Realized P/L: {sign}{replayed_pnl:,.2f} THB{fx_text} | CASH_{currency} คงเหลือ: {cash.units:,.2f} {currency}"
        )
    ledger_change = LedgerChange(kind="replace_all", rows=all_rows, tx_id=tx_id)
    return all_rows, ledger_row, res_str, ledger_change


class PortfolioTradingService:
    """Handles Trade execution, Batch holdings import, Holding edits/removals, and Price/FX sync."""

    def __init__(
        self,
        repo: PortfolioRepositoryPort,
        price_provider: MarketPricePort,
        journal_provider: TradeJournalPort,
    ) -> None:
        self.repo = repo
        self.price_provider = price_provider
        self.journal_provider = journal_provider

    # =========================================================================
    # Trade Execution
    # =========================================================================

    def execute_trade(
        self,
        symbol: str,
        asset_type: str,
        action: Literal["buy", "sell"],
        units: float,
        price: float,
        currency: Literal["THB", "USD"] = "THB",
        notes: str = "",
        portfolio_id: str = "default",
    ) -> str:
        from filelock import Timeout
        from tools.tool_errors import LOCK_TIMEOUT
        try:
            res_str, state = self._execute_trade_internal(
                symbol=symbol,
                asset_type=asset_type,
                action=action,
                units=units,
                price=price,
                currency=currency,
                notes=notes,
                portfolio_id=portfolio_id,
            )
            return res_str
        except Timeout:
            return LOCK_TIMEOUT.format(detail=f"portfolio lock '{portfolio_id}'")
        except Exception as e:
            return f"Error: {e}"

    def structured_execute_trade(
        self,
        symbol: str,
        asset_type: str,
        action: Literal["buy", "sell"],
        units: float,
        price: float,
        currency: Literal["THB", "USD"] = "THB",
        exchange_rate: Optional[float] = None,
        date: Optional[str] = None,
        notes: str = "",
        bucket_id: Optional[str] = None,
        portfolio_id: str = "default",
        paid_outside_cash: bool = False,
    ) -> PortfolioState:
        """Record a purchase or a sale.

        Args:
            paid_outside_cash: Cooperative shares paid from a salary, or held since before the portfolio was kept:
                cash stays as it is and the amount is put on record as a deposit.
        """
        _, state = self._execute_trade_internal(
            symbol=symbol,
            asset_type=asset_type,
            action=action,
            units=units,
            price=price,
            currency=currency,
            exchange_rate=exchange_rate,
            date=date,
            notes=notes,
            bucket_id=bucket_id,
            portfolio_id=portfolio_id,
            paid_outside_cash=paid_outside_cash,
        )
        return state

    def _trade_fx_rate(
        self, currency: str, exchange_rate: Optional[float], date: Optional[str], state: PortfolioState,
        is_backdate: bool,
    ) -> float:
        """The rate of this trade: given, else from the market; a guess is never used."""
        if exchange_rate is not None and exchange_rate > 0:
            trade_fx = float(exchange_rate)
            if not is_backdate:
                state.fx_rates["USDTHB"] = trade_fx
        elif currency == "USD":
            rate_val, fx_source = self.price_provider.fetch_fx_rate(date_str=date, fallback_rate=None)
            if fx_source not in ("historical", "live") or not rate_val or rate_val <= 0:
                raise ValueError(
                    "ดึงอัตรา USDTHB จากตลาดไม่สำเร็จ (source=fallback) — "
                    "กรุณาระบุ exchange_rate ของรายการนี้ด้วยตนเอง"
                )
            trade_fx = float(rate_val)
            if not is_backdate:
                state.fx_rates["USDTHB"] = trade_fx
        else:
            trade_fx = 1.0
        return trade_fx

    def _execute_trade_internal(
        self,
        symbol: str,
        asset_type: str,
        action: Literal["buy", "sell"],
        units: float,
        price: float,
        currency: Literal["THB", "USD"] = "THB",
        exchange_rate: Optional[float] = None,
        date: Optional[str] = None,
        notes: str = "",
        bucket_id: Optional[str] = None,
        portfolio_id: str = "default",
        paid_outside_cash: bool = False,
    ) -> Tuple[str, PortfolioState]:
        clean_sym = symbol.strip().upper()
        if asset_type.strip().upper() == "PVD" or clean_sym.startswith("PVD_"):
            raise ValueError("PVD holdings are maintained from BBLAM statement snapshots")
        if clean_sym in _CASH_SYMBOLS:
            raise ValueError(f"ห้ามเทรด cash sentinel ({clean_sym}) ผ่าน execute_trade — ให้ใช้ manage_cash_flow สำหรับฝาก/ถอนเงินสด")
        if units <= 0:
            raise ValueError("units ต้องมากกว่า 0")
        if price <= 0:
            raise ValueError("price ต้องมากกว่า 0")
        if action not in ("buy", "sell"):
            raise ValueError("action ต้องเป็น 'buy' หรือ 'sell'")
        if currency not in ("THB", "USD"):
            raise ValueError("currency ต้องเป็น 'THB' หรือ 'USD'")
        validate_not_future(date, _now_iso())

        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            existing_rows = uow.read_trade_log_locked()
            asset_type = _type_to_trade(
                clean_sym, asset_type, action, currency, _find_holding(state, clean_sym), existing_rows
            )
            if paid_outside_cash and not (is_coop(asset_type) and action == "buy"):
                raise ValueError("หักจากเงินเดือน / ยอดยกมา ใช้ได้กับการซื้อหุ้นสหกรณ์เท่านั้น")
            today_str = _now_iso()[:10]
            is_backdate = bool(date and date.strip() and date.strip() < today_str)

            trade_fx = self._trade_fx_rate(currency, exchange_rate, date, state, is_backdate)

            if currency == "USD":
                seed_fx_if_missing(state, trade_fx)
            cash = _require_cash(state, currency)

            cost_native = Decimal(str(units)) * Decimal(str(price))
            total_cost_native = float(quantize_decimal(cost_native, MONEY_QUANTUM))
            fx_rate_for_log = trade_fx if currency == "USD" else 1.0
            tx_id = f"tx_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
            ts_str = f"{date.strip()} 12:00:00" if date and date.strip() else _now_iso().replace("T", " ")

            ledger_row = _new_ledger_row(
                asset_type, action, units, price, currency, notes, paid_outside_cash, clean_sym, trade_fx,
                cost_native, tx_id, ts_str,
            )

            holding = _find_holding(state, clean_sym)
            pre_trade_units = holding.units if holding is not None and holding.status == "active" else 0.0

            if action == "buy":
                res_str = _buy(
                    asset_type, units, price, currency, bucket_id, paid_outside_cash, clean_sym, state, trade_fx,
                    cash, cost_native, total_cost_native, fx_rate_for_log, ts_str, ledger_row, holding,
                )

            elif action == "sell":
                res_str = _sell(
                    units, price, currency, clean_sym, state, cash, cost_native, fx_rate_for_log, ledger_row,
                    holding,
                )
            is_out_of_order, ledger_backed = _compare_with_ledger(
                currency, clean_sym, existing_rows, ts_str, pre_trade_units,
            )
            needs_replay = ledger_backed and (currency == "USD" or is_out_of_order)
            if not ledger_backed and currency == "USD":
                live_holding = _find_holding(state, clean_sym)
                if live_holding is not None:
                    live_holding.cost_basis_thb = None
            if needs_replay:
                all_rows, ledger_row, res_str, ledger_change = _replay_symbol(
                    action, units, price, currency, clean_sym, state, existing_rows, cash, tx_id, ledger_row,
                    res_str, is_out_of_order,
                )
            else:
                all_rows = list(existing_rows) + [ledger_row]
                ledger_change = LedgerChange(kind="append", row=ledger_row, tx_id=tx_id)
            state.summary.total_realized_profit_ytd = compute_realized_pnl_ytd(all_rows, _now_iso())

            content = f"**[TRADE NOTE - {clean_sym}]** {action.upper()} {units_text(units)} @ {price:,.4f} {currency}"
            if notes and notes.strip():
                content += f" — {notes.strip()}"
            recalc_all(state)
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=ledger_change,
                    durable_events=[paid_in_event(ledger_row)] if paid_outside_cash else [],
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="trade_executed",
                            message=content,
                            date_str=date,
                            metadata={"transaction_id": tx_id, "symbol": clean_sym},
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )

            return res_str, state

    # =========================================================================
    # Batch Holdings Import
    # =========================================================================

    def batch_import_holdings(
        self,
        assets_list: Union[List[Dict], str],
        mode: Literal["merge", "overwrite"] = "merge",
        reset_cash_usd: bool = False,
        portfolio_id: str = "default",
    ) -> str:
        from filelock import Timeout
        from tools.tool_errors import LOCK_TIMEOUT
        if mode not in ("merge", "overwrite"):
            return "Error: mode ต้องเป็น 'merge' หรือ 'overwrite'"

        if not isinstance(assets_list, (list, str)):
            return "Error: assets_list ต้องเป็น list"

        if isinstance(assets_list, str):
            try:
                raw_list = json.loads(assets_list)
            except Exception:
                return "Error: assets_list ต้องเป็น list"
        else:
            raw_list = assets_list

        if not isinstance(raw_list, list):
            return "Error: assets_list ต้องเป็น list"

        if mode == "merge" and len(raw_list) == 0:
            return "Error: assets_list ต้องเป็น list ที่ไม่ว่าง"

        for item in raw_list:
            if not isinstance(item, dict):
                return "Error: item ใน assets_list ไม่ใช่ dict"
            for required_k in ("symbol", "units", "avg_cost"):
                if required_k not in item:
                    return f"Error: item field ขาดหรือ format ผิด ({required_k})"
            sym = str(item.get("symbol", "")).strip().upper()
            if not sym:
                return "Error: symbol ว่าง"
            if str(item.get("asset_type") or "").strip().upper() == "PVD" or sym.startswith("PVD_"):
                return "Error: PVD holdings ต้องนำเข้าผ่าน BBLAM PVD statement เท่านั้น"
            if sym in _CASH_SYMBOLS:
                return "Error: ห้ามนำเข้า cash sentinel (CASH_THB/CASH_USD) ผ่าน batch_import_holdings"
            try:
                u = float(item["units"])
                c = float(item["avg_cost"])
            except (ValueError, TypeError):
                return "Error: units หรือ avg_cost ต้องเป็นตัวเลข"
            if u <= 0:
                return "Error: units ต้องมากกว่า 0"
            if c <= 0:
                return "Error: avg_cost ต้องมากกว่า 0"
            curr = str(item.get("currency", "THB")).strip().upper()
            if curr not in ("THB", "USD"):
                return "Error: currency ต้องเป็น 'THB' หรือ 'USD'"
            if item.get("current_price") is not None:
                try:
                    cp = float(item["current_price"])
                except (ValueError, TypeError):
                    return "Error: current_price format ผิด"
                if cp <= 0:
                    return "Error: current_price ต้องมากกว่า 0"

        syms = [str(i["symbol"]).strip().upper() for i in raw_list]
        if len(syms) != len(set(syms)):
            return "Error: มี duplicate symbol ซ้ำกันใน assets_list"

        pid = validate_portfolio_id(portfolio_id)
        try:
            with self.repo.unit_of_work(pid) as uow:
                state = uow.load_state()
                current_fx = state.fx_rates.get("USDTHB") or 0.0
                usd_items = [
                    str(item["symbol"]).strip().upper()
                    for item in raw_list
                    if str(item.get("currency", "THB")).strip().upper() == "USD"
                ]
                if usd_items and current_fx <= 0:
                    return (
                        "Error: ยังไม่มีอัตรา USDTHB ในพอร์ต — กรุณาอัปเดต FX ก่อนนำเข้าสินทรัพย์ USD "
                        f"({', '.join(usd_items[:5])})"
                    )

                if mode == "overwrite":
                    cash_holdings = [h for h in state.holdings if h.asset_type == "Cash"]
                    if reset_cash_usd:
                        for ch in cash_holdings:
                            if ch.symbol == CASH_USD_SYMBOL:
                                ch.units = 0.0
                    state.holdings = cash_holdings

                provided_count = 0
                fetched_count = 0
                fallback_count = 0

                for item in raw_list:
                    sym = str(item["symbol"]).strip().upper()
                    asset_type = item.get("asset_type", "Stock")
                    if is_coop(asset_type):
                        asset_type = COOP_ASSET_TYPE
                    units = float(item["units"])
                    avg_cost = float(item["avg_cost"])
                    ccy = str(item.get("currency", "THB")).strip().upper()

                    h = _find_holding(state, sym)
                    if h is None:
                        h = Holding(symbol=sym, asset_type=asset_type, units=0.0)
                        state.holdings.append(h)
                    if is_coop(h.asset_type) and ccy != "THB":
                        return "Error: หุ้นสหกรณ์ใช้เงินบาทเท่านั้น"

                    h.units = units
                    h.status = "active"
                    h.archived_at = None

                    today = datetime.now(BANGKOK_TZ).date().isoformat()
                    price_day: Optional[str] = today
                    if item.get("current_price") is not None:
                        cprice = float(item["current_price"])
                        provided_count += 1
                    elif is_coop(h.asset_type):
                        cprice = avg_cost  # what was paid is what the shares are worth
                        provided_count += 1
                    else:
                        fetched = None
                        try:
                            if self.price_provider:
                                fetched, source_day = self.price_provider.fetch_quote(sym, ccy)
                                price_day = min(source_day or today, today)
                        except Exception:
                            fetched = None

                        if fetched is not None and fetched > 0:
                            cprice = fetched
                            fetched_count += 1
                        else:
                            cprice = avg_cost
                            fallback_count += 1
                            price_day = None  # the cost stands in for a price nobody has seen

                    if ccy == "USD":
                        h.avg_cost_usd = avg_cost
                        h.avg_cost_thb = None
                        h.cost_basis_thb = None  # manual import: no ledger FX history
                        h.current_price_usd = cprice
                        h.current_price_thb = round(cprice * current_fx, _MONEY_DP)
                    else:
                        h.avg_cost_thb = avg_cost
                        h.avg_cost_usd = None
                        h.current_price_thb = cprice
                        h.current_price_usd = round(cprice / current_fx, _MONEY_DP) if current_fx > 0 else None
                    h.price_as_of = price_day

                recalc_all(state)
                uow.commit(state, LedgerChange(kind="unchanged"))
                mode_tag = "OVERWRITE" if mode == "overwrite" else "MERGE"
                return f"[IMPORT {mode_tag}] นำเข้าสำเร็จ {len(raw_list)} รายการ (provided={provided_count}, fetched={fetched_count}, fallback={fallback_count})"
        except Timeout:
            return LOCK_TIMEOUT.format(detail=f"portfolio lock '{pid}'")

    # =========================================================================
    # Holding Edits and Removals
    # =========================================================================

    def edit_holding(
        self,
        symbol: str,
        units: Optional[float] = None,
        avg_cost: Optional[float] = None,
        accumulated_dividend_thb: Optional[float] = None,
        asset_type: Optional[str] = None,
        reason: str = "",
        portfolio_id: str = "default",
    ) -> str:
        from filelock import Timeout
        from tools.tool_errors import LOCK_TIMEOUT
        try:
            res_str, _ = self._edit_holding_internal(
                symbol=symbol,
                units=units,
                avg_cost=avg_cost,
                accumulated_dividend_thb=accumulated_dividend_thb,
                asset_type=asset_type,
                reason=reason,
                portfolio_id=portfolio_id,
            )
            return res_str
        except Timeout:
            return LOCK_TIMEOUT.format(detail=f"portfolio lock '{portfolio_id}'")
        except Exception as e:
            return f"Error: {e}"

    def structured_edit_holding(
        self,
        symbol: str,
        units: Optional[float] = None,
        avg_cost: Optional[float] = None,
        accumulated_dividend_thb: Optional[float] = None,
        asset_type: Optional[str] = None,
        reason: str = "",
        bucket_id: Optional[str] = None,
        portfolio_id: str = "default",
        dividend_withholding_rate: Optional[float] = None,
        reset_dividend_withholding_rate: bool = False,
        market: Optional[str] = None,
        reset_market: bool = False,
        resume_dividend_sync: bool = False,
        reset_bucket: bool = False,
    ) -> PortfolioState:
        _, state = self._edit_holding_internal(
            symbol=symbol,
            units=units,
            avg_cost=avg_cost,
            accumulated_dividend_thb=accumulated_dividend_thb,
            asset_type=asset_type,
            reason=reason,
            bucket_id=bucket_id,
            portfolio_id=portfolio_id,
            dividend_withholding_rate=dividend_withholding_rate,
            reset_dividend_withholding_rate=reset_dividend_withholding_rate,
            market=market,
            reset_market=reset_market,
            resume_dividend_sync=resume_dividend_sync,
            reset_bucket=reset_bucket,
        )
        return state

    def _edit_holding_internal(
        self,
        symbol: str,
        units: Optional[float] = None,
        avg_cost: Optional[float] = None,
        accumulated_dividend_thb: Optional[float] = None,
        asset_type: Optional[str] = None,
        reason: str = "",
        bucket_id: Optional[str] = None,
        portfolio_id: str = "default",
        dividend_withholding_rate: Optional[float] = None,
        reset_dividend_withholding_rate: bool = False,
        market: Optional[str] = None,
        reset_market: bool = False,
        resume_dividend_sync: bool = False,
        reset_bucket: bool = False,
    ) -> Tuple[str, PortfolioState]:
        clean_sym = symbol.strip().upper()
        if clean_sym.startswith("PVD_"):
            raise ValueError("PVD holdings are maintained from BBLAM statement snapshots")
        if clean_sym in _CASH_SYMBOLS:
            raise ValueError(f"สินทรัพย์ {clean_sym} เป็น Cash holding ห้ามแก้ไขผ่าน edit_holding — ให้ใช้ manage_cash_flow แทน")
        if (
            units is None and avg_cost is None and accumulated_dividend_thb is None
            and asset_type is None and bucket_id is None and dividend_withholding_rate is None
            and not reset_dividend_withholding_rate and market is None and not reset_market
            and not resume_dividend_sync and not reset_bucket
        ):
            raise ValueError("ต้องระบุอย่างน้อย 1 field ที่ต้องการแก้ไข")
        clean_market = market.strip().upper() if market is not None else None
        if clean_market is not None and clean_market not in ("TH", "US"):
            raise ValueError("market ต้องเป็น 'TH' หรือ 'US'")
        if reset_market and clean_market is not None:
            raise ValueError("ระบุ market พร้อม reset_market ไม่ได้")
        if reset_bucket and bucket_id is not None:
            raise ValueError("ระบุ bucket_id พร้อม reset_bucket ไม่ได้")
        if resume_dividend_sync and accumulated_dividend_thb is not None:
            raise ValueError("ระบุ accumulated_dividend_thb พร้อม resume_dividend_sync ไม่ได้")
        if reset_dividend_withholding_rate and dividend_withholding_rate is not None:
            raise ValueError("ระบุ dividend_withholding_rate พร้อม reset_dividend_withholding_rate ไม่ได้")
        if dividend_withholding_rate is not None and not (0 <= dividend_withholding_rate <= 1):
            raise ValueError("dividend_withholding_rate ต้องอยู่ระหว่าง 0 ถึง 1")
        if units is not None and units <= 0:
            raise ValueError("units ต้องมากกว่า 0")
        if avg_cost is not None and avg_cost <= 0:
            raise ValueError("avg_cost ต้องมากกว่า 0")
        if accumulated_dividend_thb is not None and accumulated_dividend_thb < 0:
            raise ValueError("accumulated_dividend_thb ต้องไม่ติดลบ (>= 0)")

        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            h = _find_holding(state, clean_sym)
            if not h or h.status == "archived":
                raise ValueError(f"ไม่พบสินทรัพย์ '{clean_sym}' ในพอร์ต")

            changes = []
            if units is not None and abs(to_decimal(units) - to_decimal(h.units)) > _DEC_EPS:
                changes.append(f"units: {units_text(h.units)} → {units_text(units)}")
                h.units = units

            if avg_cost is not None:
                if h.avg_cost_usd is not None:
                    if abs(to_decimal(avg_cost) - h.avg_cost_usd) > _DEC_EPS:
                        changes.append(f"avg_cost_usd: ${h.avg_cost_usd:.2f} → ${avg_cost:.2f}")
                        h.avg_cost_usd = avg_cost
                elif h.avg_cost_thb is not None:
                    if abs(to_decimal(avg_cost) - h.avg_cost_thb) > _DEC_EPS:
                        changes.append(f"avg_cost_thb: {h.avg_cost_thb:.2f} → {avg_cost:.2f}")
                        h.avg_cost_thb = avg_cost
                else:
                    raise ValueError(f"สินทรัพย์ {clean_sym} ไม่มี avg_cost_thb/usd เดิม ไม่สามารถแก้ไข avg_cost ได้")

            if accumulated_dividend_thb is not None:
                old_div = to_decimal(h.accumulated_dividend_thb)
                if abs(to_decimal(accumulated_dividend_thb) - old_div) > _DEC_EPS:
                    changes.append(f"accumulated_dividend_thb: {old_div:.2f} → {accumulated_dividend_thb:.2f}")
                    h.accumulated_dividend_thb = accumulated_dividend_thb
                    # A hand-set total must not be overwritten by the next dividend sync.
                    if h.dividend_source != "manual":
                        changes.append(f"dividend_source: {h.dividend_source or 'none'} → manual")
                        h.dividend_source = "manual"
            if resume_dividend_sync and h.dividend_source == "manual":
                # Back to totals derived from the holding's dividend rounds (and future syncs).
                changes.append("dividend_source: manual → sync")
                h.dividend_source = None
                resum_holding_dividends(h)

            ledger_change = LedgerChange(kind="unchanged")
            if is_coop(asset_type):
                asset_type = COOP_ASSET_TYPE
            if asset_type is not None and asset_type != h.asset_type:
                if is_coop(asset_type) and h.avg_cost_usd is not None:
                    raise ValueError("หุ้นสหกรณ์ใช้เงินบาทเท่านั้น")
                changes.append(f"asset_type: {h.asset_type} → {asset_type}")
                h.asset_type = asset_type
                rows = [
                    {**r, "Asset_Type": asset_type} if str(r.get("Symbol") or "").strip().upper() == clean_sym else r
                    for r in uow.read_trade_log_locked()
                ]
                if any(str(r.get("Symbol") or "").strip().upper() == clean_sym for r in rows):
                    ledger_change = LedgerChange(kind="replace_all", rows=rows, tx_id=f"retype_{clean_sym}")
                if is_coop(asset_type):
                    h.market = None
                    value_coop_at_last_purchase(h, rows)

            if bucket_id is not None and bucket_id != h.bucket_id:
                changes.append(f"bucket_id: {h.bucket_id} → {bucket_id}")
                h.bucket_id = bucket_id
            if reset_bucket and h.bucket_id is not None:
                changes.append(f"bucket_id: {h.bucket_id} → none")
                h.bucket_id = None

            if dividend_withholding_rate is not None and dividend_withholding_rate != h.dividend_withholding_rate:
                old_rate = "default" if h.dividend_withholding_rate is None else f"{h.dividend_withholding_rate:.2%}"
                changes.append(f"dividend_withholding_rate: {old_rate} → {dividend_withholding_rate:.2%}")
                h.dividend_withholding_rate = dividend_withholding_rate
            if reset_dividend_withholding_rate and h.dividend_withholding_rate is not None:
                # Back to the currency default (THB 10% / USD 15%).
                changes.append(f"dividend_withholding_rate: {h.dividend_withholding_rate:.2%} → default")
                h.dividend_withholding_rate = None

            if clean_market is not None and clean_market != h.market:
                if not is_listed_security(h):
                    raise ValueError(
                        f"{clean_sym} ({h.asset_type}) ไม่ใช่หลักทรัพย์จดทะเบียน — ตั้งตลาดได้เฉพาะหุ้น/ETF/REIT"
                    )
                changes.append(f"market: {h.market or 'auto'} → {clean_market}")
                h.market = clean_market
            if reset_market and h.market is not None:
                # Back to automatic (derived from cost currency).
                changes.append(f"market: {h.market} → auto")
                h.market = None

            if not changes:
                raise ValueError("ค่าที่ระบุไม่มีการเปลี่ยนแปลงจากข้อมูลเดิม (เหมือนเดิม)")
            if h.avg_cost_usd is not None and any(c.startswith(("units:", "avg_cost_usd:")) for c in changes):
                # A manual correction no longer matches the ledger's historical-FX cost.
                h.cost_basis_thb = None

            reason_text = reason.strip() or "(no reason given)"
            journal_message = f"**[EDIT {clean_sym}]** {' | '.join(changes)}\n\nReason: {reason_text}"
            recalc_all(state)
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=ledger_change,
                    system_journal_events=[
                        SystemJournalEvent.from_entry(
                            event_type="holding_edited",
                            message=journal_message,
                            metadata={"symbol": clean_sym},
                        )
                    ],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )
            res_str = f"[EDIT {clean_sym}] {', '.join(changes)} (เหตุผล: {reason})"
            return res_str, state

    def _purge_holding_transactions_locked(
        self,
        uow,
        state: PortfolioState,
        symbols: List[str],
    ) -> Tuple[List[Dict], List[SystemJournalEvent], bool]:
        """Hard purge all transactions for the given symbols from the ledger, adjusting cash if necessary."""
        rows = uow.read_trade_log_locked()
        if not rows:
            return rows, [], False

        sym_set = {s.strip().upper() for s in symbols if s}
        if not sym_set:
            return rows, [], False
        state.closed_dividend_rounds = [r for r in state.closed_dividend_rounds if r.symbol not in sym_set]

        # 1. Identify already voided target IDs
        voided_target_ids = {
            str(r.get("Related_Transaction_ID") or r.get("related_transaction_id") or "").strip()
            for r in rows
            if str(r.get("Action") or r.get("action") or "").strip().upper().startswith("VOID_")
            or str(r.get("Action") or r.get("action") or "").strip().upper() == "REVERSAL"
        }

        # 2. Adjust cash for active transactions belonging to symbols being purged
        journal_events: List[SystemJournalEvent] = []
        purged_tx_ids: Set[str] = set()

        for r in rows:
            tx_id = str(r.get("Transaction_ID") or r.get("transaction_id") or "").strip()
            sym = str(r.get("Symbol") or r.get("symbol") or "").strip().upper()
            action = str(r.get("Action") or r.get("action") or "").strip().upper()
            rel_tx_id = str(r.get("Related_Transaction_ID") or r.get("related_transaction_id") or "").strip()

            if sym not in sym_set:
                continue

            if tx_id:
                purged_tx_ids.add(tx_id)

            # Only active (non-voided, non-reversal) transactions need cash refund
            if action.startswith("VOID_") or action == "REVERSAL" or rel_tx_id or tx_id in voided_target_ids:
                continue

            ccy = str(r.get("Currency") or r.get("currency") or "THB").strip().upper()
            effective_cash_adjusted = str(r.get("Cash_Adjusted") or r.get("cash_adjusted") or "YES").strip().upper() == "YES"

            net_amt_raw = r.get("Net_Amount") or r.get("net_amount")
            if net_amt_raw is not None and str(net_amt_raw).strip() != "":
                try:
                    net_cash_amount = float(Decimal(str(net_amt_raw)))
                except Exception:
                    units_val = float(r.get("Units") or r.get("units") or 0)
                    price_val = float(r.get("Price") or r.get("price") or 0)
                    net_cash_amount = units_val * price_val
            else:
                units_val = float(r.get("Units") or r.get("units") or 0)
                price_val = float(r.get("Price") or r.get("price") or 0)
                net_cash_amount = units_val * price_val

            if effective_cash_adjusted:
                cash = _require_cash(state, ccy)
                if action == "BUY":
                    cash.units = apply_cash_delta(cash.units, net_cash_amount)
                elif action == "SELL":
                    cash.units = apply_cash_delta(cash.units, -net_cash_amount)

        # 3. Purge all rows for sym_set and any reversal rows referring to purged tx_ids
        final_rows = [
            r for r in rows
            if str(r.get("Symbol") or r.get("symbol") or "").strip().upper() not in sym_set
            and str(r.get("Related_Transaction_ID") or r.get("related_transaction_id") or "").strip() not in purged_tx_ids
            and str(r.get("Transaction_ID") or r.get("transaction_id") or "").strip() not in purged_tx_ids
        ]

        for sym in sym_set:
            purged_count = len([r for r in rows if str(r.get("Symbol") or r.get("symbol") or "").strip().upper() == sym])
            if purged_count > 0:
                journal_events.append(
                    SystemJournalEvent.from_entry(
                        event_type="transactions_purged",
                        message=f"**[TRANSACTIONS PURGED]** ลบประวัติธุรกรรมทั้งหมดของ {sym} ({purged_count} รายการ) ออกจากระบบ",
                        metadata={"symbol": sym, "purged_count": purged_count},
                    )
                )

        state.summary.total_realized_profit_ytd = compute_realized_pnl_ytd(final_rows, _now_iso())

        had_changes = len(final_rows) != len(rows)
        return final_rows, journal_events, had_changes

    _void_holding_transactions_locked = _purge_holding_transactions_locked

    def _paid_in_of_removed(self, portfolio_id: str, before: List[Dict], after: List[Dict]) -> List[Dict]:
        kept = {str(r.get("Transaction_ID")) for r in after}
        return paid_in_changes(self.repo, portfolio_id, before, lambda trade_id: trade_id not in kept)

    def structured_remove_holding(self, symbol: str, portfolio_id: str = "default") -> PortfolioState:
        clean_sym = symbol.strip().upper()
        if clean_sym.startswith("PVD_"):
            raise ValueError("PVD holdings ลบจากรายการทั่วไปไม่ได้; ใช้การ reset พอร์ตเต็มรูปแบบ")
        if clean_sym in _CASH_SYMBOLS:
            raise ValueError("ห้ามลบ cash sentinel")
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            target = _find_holding(state, clean_sym)
            rows = uow.read_trade_log_locked()
            has_trades = any(str(r.get("Symbol") or r.get("symbol") or "").strip().upper() == clean_sym for r in rows)
            if not target and not has_trades:
                raise ValueError(f"ไม่พบสินทรัพย์ {clean_sym} ในพอร์ต")
            if target:
                state.holdings.remove(target)

            final_rows, purge_events, had_changes = self._purge_holding_transactions_locked(
                uow, state, [clean_sym]
            )
            ledger_change = (
                LedgerChange(kind="replace_all", rows=final_rows, tx_id="holding_remove")
                if had_changes
                else LedgerChange(kind="unchanged")
            )

            remove_event = SystemJournalEvent.from_entry(
                event_type="holding_removed",
                message=f"**[REMOVE {clean_sym}]** ลบสินทรัพย์ออกจากพอร์ตโดยตรง",
                metadata={"symbol": clean_sym},
            )

            recalc_all(state)
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=ledger_change,
                    durable_events=self._paid_in_of_removed(pid, rows, final_rows),
                    system_journal_events=purge_events + [remove_event],
                    deleted_symbols=[clean_sym],
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )
            return state

    def structured_batch_remove_holdings(self, symbols: List[str], portfolio_id: str = "default") -> PortfolioState:
        if any(symbol.strip().upper().startswith("PVD_") for symbol in symbols):
            raise ValueError("PVD holdings ลบจากรายการทั่วไปไม่ได้; ใช้การ reset พอร์ตเต็มรูปแบบ")
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            remove_events: List[SystemJournalEvent] = []
            clean_syms = []
            for sym in symbols:
                clean_sym = sym.strip().upper()
                if clean_sym in _CASH_SYMBOLS:
                    continue
                clean_syms.append(clean_sym)
                target = _find_holding(state, clean_sym)
                if target:
                    state.holdings.remove(target)
                    remove_events.append(
                        SystemJournalEvent.from_entry(
                            event_type="holding_removed",
                            message=f"**[REMOVE {clean_sym}]** ลบสินทรัพย์ออกจากพอร์ตโดยตรง",
                            metadata={"symbol": clean_sym},
                        )
                    )

            rows = uow.read_trade_log_locked()
            final_rows, purge_events, had_changes = self._purge_holding_transactions_locked(
                uow, state, clean_syms
            )
            ledger_change = (
                LedgerChange(kind="replace_all", rows=final_rows, tx_id="batch_holding_remove")
                if had_changes
                else LedgerChange(kind="unchanged")
            )

            recalc_all(state)
            commit_mutation(
                uow,
                state,
                PortfolioMutation(
                    ledger_change=ledger_change,
                    durable_events=self._paid_in_of_removed(pid, rows, final_rows),
                    system_journal_events=purge_events + remove_events,
                    deleted_symbols=clean_syms,
                ),
                journal_provider=self.journal_provider,
                portfolio_id=pid,
            )
            return state

    # =========================================================================
    # Market Price & FX Updates
    # =========================================================================

    def update_fx_rate(self, rate: Optional[float] = None, portfolio_id: str = "default") -> str:
        from filelock import Timeout
        from tools.tool_errors import LOCK_TIMEOUT
        if rate is not None:
            if rate <= 0:
                return "Error: rate ต้องมากกว่า 0"
            new_rate = float(rate)
            source = "manual"
        else:
            try:
                rate_val, fx_source = self.price_provider.fetch_fx_rate()
                new_rate = rate_val if fx_source in ("historical", "live") else None
            except Exception:
                new_rate = None
            if new_rate is None or new_rate <= 0:
                return "Error: auto-fetch FX ล้มเหลว กรุณาระบุ rate ด้วยตนเอง"
            source = "yfinance"

        pid = validate_portfolio_id(portfolio_id)
        try:
            with self.repo.unit_of_work(pid) as uow:
                state = uow.load_state()
                old_rate = state.fx_rates.get("USDTHB")
                old_text = f"{old_rate:.4f}" if old_rate else "N/A"
                state.fx_rates["USDTHB"] = new_rate
                recalc_all(state)
                uow.commit(state, LedgerChange(kind="unchanged"))
                return f"[FX {source}] USDTHB: {old_text} → {new_rate:.4f}"
        except Timeout:
            return LOCK_TIMEOUT.format(detail=f"portfolio lock '{pid}'")
        except Exception as e:
            return f"Error: {e}"

    def sync_market_prices(self, portfolio_id: str = "default") -> str:
        from filelock import Timeout
        from tools.tool_errors import LOCK_TIMEOUT

        pid = validate_portfolio_id(portfolio_id)
        try:
            with self.repo.unit_of_work(pid) as uow:
                state = uow.load_state()
                has_non_cash = any(
                    h.asset_type != "Cash" and not is_coop(h.asset_type) and h.status == "active" and h.units > _FLOAT_EPS
                    for h in state.holdings
                )
                results = self.price_provider.refresh_portfolio_prices(state)
                if not results and not has_non_cash:
                    return f"[SYNC] {pid}: no non-cash holdings to update"

                # Filter out auxiliary rates like USDTHB when assessing holding refresh counts
                holding_results = {k: v for k, v in results.items() if k != "USDTHB"}
                target_items = holding_results if holding_results else results

                def _is_failed(v: str) -> bool:
                    v_lower = str(v).lower()
                    return (
                        v_lower.startswith("fetch failed")
                        or v_lower.startswith("error")
                        or v_lower.startswith("timeout")
                        or v_lower == "no_data"
                    )

                total_count = len(target_items)
                failed_items = [f"{key}={value}" for key, value in target_items.items() if _is_failed(value)]
                success_count = total_count - len(failed_items)
                recalc_all(state)
                uow.commit(state, LedgerChange(kind="unchanged"))

                if failed_items:
                    return (
                        f"[SYNC] updated prices: refreshed {success_count}/{total_count} "
                        f"({', '.join(failed_items)})"
                    )
                return f"[SYNC] updated prices: refreshed {success_count}/{total_count}"
        except Timeout:
            return LOCK_TIMEOUT.format(detail=f"portfolio lock '{pid}'")
        except Exception as exc:
            return f"Error: {exc}"

    # =========================================================================
    # Pre-Trade Policy Action Evaluation
    # =========================================================================

    def evaluate_pretrade_action_policy(
        self,
        ticker: str,
        market: Literal["TH", "US"],
        scorecard: DeterministicScorecard,
        quant_signals: QuantSignals,
        policy: Optional[PortfolioPolicy] = None,
        current_price: Optional[float] = None,
        fx_rate_portfolio_to_asset: Optional[float] = 1.0,
        portfolio_id: str = "default",
        sector_map: Optional[Dict[str, str]] = None,
    ) -> PortfolioActionVerdict:
        """Evaluates pre-trade multi-constraint sizing against current portfolio UoW state."""
        san_ticker = ticker.strip().upper()
        local_currency = "THB" if market == "TH" else "USD"
        if policy is None:
            return compute_portfolio_action(
                ticker=san_ticker,
                market=market,
                scorecard=scorecard,
                quant_signals=quant_signals,
                policy=None,
                portfolio_state=None,
                current_price=current_price,
                fx_rate_portfolio_to_asset=fx_rate_portfolio_to_asset,
            )

        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()

        action_state, missing_fx_reason = build_action_portfolio_state(
            state,
            market=market,
            target_ticker=san_ticker,
            target_sector=quant_signals.peer_sector,
            sector_map=sector_map,
        )
        if missing_fx_reason is not None or action_state is None:
            return PortfolioActionVerdict(
                ticker=san_ticker,
                portfolio_id=policy.portfolio_id,
                action="RESTRICTED_MISSING_FX",
                security_stance=scorecard.action_stance,
                currency=local_currency,
                action_reasoning=missing_fx_reason or "Missing valid FX rate for cross-currency action evaluation",
                status="unavailable",
            )

        return compute_portfolio_action(
            ticker=san_ticker,
            market=market,
            scorecard=scorecard,
            quant_signals=quant_signals,
            policy=policy,
            portfolio_state=action_state,
            current_price=current_price,
            fx_rate_portfolio_to_asset=fx_rate_portfolio_to_asset,
        )
