from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Literal, Optional, List, Dict, Tuple, Union
from core.logger import get_logger
from core.portfolio.security_identity import is_coop
from .constants import (
    ALLOCATION_SUM_TOLERANCE_PCT,
    CASH_THB_SYMBOL,
    CASH_USD_SYMBOL,
    _DEC_EPS,
    _FLOAT_EPS,
    _MONEY_DP,
    _COST_DP,
    _PCT_DP,
    MARKET_CAP_MEGA_USD,
    MARKET_CAP_LARGE_USD,
    MARKET_CAP_MID_USD,
    DEFAULT_DIVIDEND_WITHHOLDING_RATES,
    DIVIDENDS_CONFIRMED_FROM,
)
from .models import (
    DividendRound,
    FxToConfirm,
    Holding,
    PortfolioState,
    Summary,
    TradeFeeBreakdown,
    TradeImportItem,
    UNITS_QUANTUM,
    PRICE_QUANTUM,
    MONEY_QUANTUM,
    quantize_decimal,
    _now_iso,
)

log = get_logger(__name__)


def validate_reconciliation_invariant(
    units: Union[Decimal, float, str],
    price: Union[Decimal, float, str],
    gross_amount: Union[Decimal, float, str],
    fees: Union[TradeFeeBreakdown, Dict, Decimal, float, str],
    net_amount: Union[Decimal, float, str],
    action: str,
) -> Tuple[bool, str]:
    """Pure two-stage reconciliation for financial trade records.

    Stage 1 (Line-item level): Units * Price ~= Gross Amount within +/- 0.01
    Stage 2 (Statement level): Gross +/- Fees == Net Amount within +/- 0.01
    """
    try:
        u = quantize_decimal(units, UNITS_QUANTUM)
        p = quantize_decimal(price, PRICE_QUANTUM)
        gross = quantize_decimal(gross_amount, MONEY_QUANTUM)
        net = quantize_decimal(net_amount, MONEY_QUANTUM)

        if isinstance(fees, TradeFeeBreakdown):
            total_fees = fees.total_fees
        elif isinstance(fees, dict):
            total_fees = quantize_decimal(
                Decimal(str(fees.get("commission", "0.00") or "0.00"))
                + Decimal(str(fees.get("vat", "0.00") or "0.00"))
                + Decimal(str(fees.get("other_fees", "0.00") or "0.00")),
                MONEY_QUANTUM,
            )
        else:
            total_fees = quantize_decimal(fees, MONEY_QUANTUM)

        # Stage 2: Statement level Gross +/- Fees == Net
        act = action.strip().upper()
        if act == "BUY":
            expected_net = quantize_decimal(gross + total_fees, MONEY_QUANTUM)
        elif act == "SELL":
            expected_net = quantize_decimal(gross - total_fees, MONEY_QUANTUM)
        else:
            return False, f"Unsupported action '{action}' for reconciliation"

        stmt_diff = abs(expected_net - net)
        if stmt_diff > Decimal("0.01"):
            return False, f"Statement mismatch: Gross ({gross}) {'+' if act == 'BUY' else '-'} Fees ({total_fees}) = {expected_net} != Net ({net}), diff={stmt_diff}"

        # Stage 1: Line-item Units * Price vs Gross
        computed_gross = quantize_decimal(u * p, MONEY_QUANTUM)
        line_diff = abs(computed_gross - gross)

        # In fractional share trading (e.g. US fractional shares on Dime/DriveWealth), brokers
        # round the displayed execution unit price on confirmation notes to 2 decimal places
        # (e.g. $7.23 instead of $7.2325), causing a small rounding discrepancy between
        # Units * DisplayPrice and the exact Gross.
        # If the statement balance (Gross +/- Fees == Net) holds exactly (stmt_diff <= 0.01),
        # we allow the line-item rounding discrepancy up to the theoretical maximum rounding
        # bound from a 2-decimal rounded price: Units * 0.005 + 0.01
        is_fractional = (u % Decimal("1")) != Decimal("0")
        max_allowed_line_diff = Decimal("0.01")
        if is_fractional and stmt_diff <= Decimal("0.01"):
            fractional_bound = quantize_decimal(u * Decimal("0.005") + Decimal("0.01"), MONEY_QUANTUM)
            max_allowed_line_diff = max(Decimal("0.01"), fractional_bound)

        if line_diff > max_allowed_line_diff:
            return False, f"Line-item mismatch: Units ({u}) * Price ({p}) = {computed_gross} != Gross ({gross}), diff={line_diff}"

        return True, "OK"
    except Exception as e:
        return False, f"Reconciliation calculation error: {e}"


def allocate_document_fees_pro_rata(
    line_gross_amounts: List[Union[Decimal, float, str]],
    total_fee: Union[Decimal, float, str],
) -> List[Decimal]:
    """Allocate lump-sum document fee proportionally across lines by gross amount.

    Tie-breaker: Residual pennies are allocated to the line with the largest gross amount.
    """
    fee = quantize_decimal(total_fee, MONEY_QUANTUM)
    grosses = [quantize_decimal(g, MONEY_QUANTUM) for g in line_gross_amounts]
    total_gross = sum(grosses)

    if not grosses:
        return []
    if total_gross <= Decimal("0.00") or fee == Decimal("0.00"):
        n = Decimal(len(grosses))
        base = quantize_decimal(fee / n, MONEY_QUANTUM)
        allocated = [base for _ in grosses]
        residual = fee - sum(allocated)
        # Spread the signed residual one quantum at a time so the lines always
        # sum to the fee exactly and no single line is pushed below zero.
        step = MONEY_QUANTUM if residual > 0 else -MONEY_QUANTUM
        idx = 0
        while residual != Decimal("0.00"):
            allocated[idx % len(allocated)] += step
            residual -= step
            idx += 1
        return allocated

    allocated = []
    for g in grosses:
        line_fee = quantize_decimal((g / total_gross) * fee, MONEY_QUANTUM)
        allocated.append(line_fee)

    residual = fee - sum(allocated)
    if residual != Decimal("0.00"):
        max_idx = max(range(len(grosses)), key=lambda i: grosses[i])
        allocated[max_idx] += residual

    return allocated


def calc_weighted_avg_cost(
    prev_units: Union[Decimal, float],
    prev_cost: Union[Decimal, float],
    new_units: Union[Decimal, float],
    new_price: Union[Decimal, float],
) -> float:
    """คำนวณ Weighted-Average Cost Basis ด้วย Decimal Precision."""
    u_prev = Decimal(str(prev_units))
    c_prev = Decimal(str(prev_cost))
    u_new = Decimal(str(new_units))
    p_new = Decimal(str(new_price))

    total_units = u_prev + u_new
    if total_units <= Decimal("0.0000001"):
        return 0.0
    total_cost = (u_prev * c_prev) + (u_new * p_new)
    res = total_cost / total_units
    return float(quantize_decimal(res, Decimal("0.000001")))


def calc_realized_pnl(
    avg_cost: Union[Decimal, float],
    sell_units: Union[Decimal, float],
    sell_price: Union[Decimal, float],
    fx_rate: Union[Decimal, float] = 1.0,
) -> float:
    """คำนวณ Realized P&L ในสกุลเงิน THB ด้วย Decimal Precision."""
    c_avg = Decimal(str(avg_cost))
    u_sell = Decimal(str(sell_units))
    p_sell = Decimal(str(sell_price))
    fx = Decimal(str(fx_rate))

    pnl_native = (p_sell - c_avg) * u_sell
    pnl_thb = quantize_decimal(pnl_native * fx, MONEY_QUANTUM)
    return float(pnl_thb)


def resolve_refresh_fx(
    prior_rate: Optional[float],
    fetched_rate: Optional[float],
    fetched_source: str,
) -> Tuple[Optional[float], str]:
    """Decide which USDTHB rate a price refresh may persist.

    A market rate ("historical"/"live") replaces the portfolio rate. A provider
    "fallback" is never persisted: the portfolio keeps its previous valid rate,
    or has none (returns ``None``) so downstream valuation fails closed.
    """
    if fetched_source in ("historical", "live") and fetched_rate is not None and fetched_rate > 0:
        return float(fetched_rate), f"{fetched_rate:.4f} ({fetched_source})"
    if prior_rate is not None and prior_rate > 0:
        return float(prior_rate), f"{prior_rate:.4f} (fetch failed — kept previous)"
    return None, "unavailable (fetch failed, no previous rate)"


# A real daily move of USD/THB is well under this, and the rate reprices every dollar asset at once.
MAX_FX_MOVE_PCT = Decimal("5")
MAX_PRICE_MOVE_PCT = Decimal("40")


def price_jump_pct(
    old: Optional[float], new: float, limit_pct: Union[Decimal, int] = MAX_PRICE_MOVE_PCT
) -> Optional[Decimal]:
    """Percent change when it is beyond the limit, else None. Nothing to compare with is no jump."""
    if old is None or old <= 0:
        return None
    before = Decimal(str(old))
    change = (Decimal(str(new)) - before) / before * 100
    return change if abs(change) > limit_pct else None


def confirm_refresh_fx(
    prior_rate: Optional[float], fetched_rate: float, waiting: Optional[FxToConfirm], today: date
) -> Tuple[bool, Optional[FxToConfirm]]:
    """Whether to use a market rate now, and the rate still waiting to be confirmed.

    A rate far from the saved one waits until a fetch on a later day gives about the same.
    """
    if price_jump_pct(prior_rate, fetched_rate, MAX_FX_MOVE_PCT) is None:
        return True, None
    if waiting is None or price_jump_pct(waiting.rate, fetched_rate, MAX_FX_MOVE_PCT) is not None:
        return False, FxToConfirm(rate=fetched_rate, first_seen=today)
    if waiting.first_seen < today:
        return True, None
    return False, waiting


def calc_holding_currency(h: Holding) -> str:
    """Determine currency of a holding."""
    if h.symbol == CASH_USD_SYMBOL:
        return "USD"
    if h.symbol == CASH_THB_SYMBOL:
        return "THB"
    if h.avg_cost_usd is not None:
        return "USD"
    if h.avg_cost_thb is not None:
        return "THB"
    return "UNKNOWN"


# Asset types that are not exchange-listed securities (no market dividend feed).
_UNLISTED_ASSET_KEYWORDS = ("cash", "fund", "gold", "bond", "pvd", "rmf", "ssf", "thaiesg", "coop")


def is_listed_security(h: Holding) -> bool:
    """True for holdings that trade on an exchange (stocks, ETFs, REITs)."""
    asset_type = str(getattr(h, "asset_type", "") or "").strip().lower()
    symbol = str(getattr(h, "symbol", "") or "").strip().upper()
    if symbol in (CASH_THB_SYMBOL, CASH_USD_SYMBOL) or symbol.startswith("PVD_"):
        return False
    return not any(k in asset_type for k in _UNLISTED_ASSET_KEYWORDS)


def resolve_listing_market(h: Holding) -> Optional[Literal["TH", "US"]]:
    """Exchange of a listed holding: explicit ``market`` first, else its cost currency.

    Returns None for unlisted assets (funds, gold, cash, PVD) and when neither is known.
    """
    if not is_listed_security(h):
        return None
    explicit = getattr(h, "market", None)
    if explicit:
        return explicit
    if getattr(h, "avg_cost_usd", None) is not None:
        return "US"
    if getattr(h, "avg_cost_thb", None) is not None:
        return "TH"
    return None


MARKET_CURRENCY: Dict[str, str] = {"TH": "THB", "US": "USD"}


_PCT_QUANTUM = Decimal("0.01")
_HUNDRED = Decimal("100")
_ZERO = Decimal("0")


def _d(val: Any) -> Decimal:
    """Convert numeric value to exact Decimal without binary float drift."""
    if val is None or isinstance(val, bool):
        return _ZERO
    if isinstance(val, Decimal):
        return val if val.is_finite() else _ZERO
    try:
        dec = Decimal(str(val))
        return dec if dec.is_finite() else _ZERO
    except Exception:
        return _ZERO


def _q_money(val: Decimal) -> float:
    return float(val.quantize(MONEY_QUANTUM, rounding=ROUND_HALF_UP))


def _q_money_d(val: Decimal) -> Decimal:
    """Money quantization that stays Decimal, for assignment into Decimal model fields (B2)."""
    return val.quantize(MONEY_QUANTUM, rounding=ROUND_HALF_UP)


def apply_cash_delta(current_units: Any, delta: Any) -> Decimal:
    """Return cash balance ``current_units + delta`` computed in Decimal, quantized to money precision."""
    return _q_money_d(_d(current_units) + _d(delta))


def _q_pct(val: Decimal) -> float:
    return float(val.quantize(_PCT_QUANTUM, rounding=ROUND_HALF_UP))


# A recorded payout matches a synced round when its date falls in [ex_date, pay_date + grace].
DIVIDEND_MATCH_GRACE_DAYS = 15
# Assumed gap between ex-date and payment when a provider gives no pay date.
DIVIDEND_DEFAULT_PAY_LAG_DAYS = 21


def _round_field(rnd: Any, name: str) -> Any:
    return rnd.get(name) if isinstance(rnd, dict) else getattr(rnd, name, None)


def is_recorded_dividend(rnd: Any) -> bool:
    """True for a payout the user recorded (cash actually received), not a synced round."""
    return _round_field(rnd, "origin") == "recorded"


def match_recorded_dividends(synced_rounds: List[Any], recorded_rounds: List[Any]) -> Dict[int, int]:
    """Pair recorded payouts with the synced rounds they settle: {synced_idx: recorded_idx}.

    A recorded payout dated ``d`` settles a synced round with ex-date ``e`` / pay date ``p``
    (``e + 21d`` when unknown) when ``e <= d <= p + 15d``. Each side matches at most once;
    a recorded payout takes the eligible round whose pay date is closest to it.
    """
    from datetime import date as _date, timedelta as _td

    def _parse(value: Any) -> Optional[_date]:
        try:
            return _date.fromisoformat(str(value)[:10]) if value else None
        except ValueError:
            return None

    windows = []
    for idx, rnd in enumerate(synced_rounds):
        ex_d = _parse(_round_field(rnd, "ex_date"))
        if ex_d is None:
            continue
        pay_d = _parse(_round_field(rnd, "pay_date")) or ex_d + _td(days=DIVIDEND_DEFAULT_PAY_LAG_DAYS)
        windows.append((idx, ex_d, pay_d))

    matches: Dict[int, int] = {}
    for r_idx, rec in sorted(enumerate(recorded_rounds), key=lambda item: str(_round_field(item[1], "pay_date") or "")):
        paid = _parse(_round_field(rec, "pay_date") or _round_field(rec, "ex_date"))
        if paid is None:
            continue
        eligible = [
            (abs((pay_d - paid).days), idx)
            for idx, ex_d, pay_d in windows
            if idx not in matches and ex_d <= paid <= pay_d + _td(days=DIVIDEND_MATCH_GRACE_DAYS)
        ]
        if eligible:
            matches[min(eligible)[1]] = r_idx
    return matches


def resum_holding_dividends(h: Holding) -> None:
    """Anti-drift: rebuild a holding's dividend totals from its dividend_rounds.

    Received rounds feed accumulated_*, upcoming rounds feed upcoming_*. Native totals stay in
    the holding's currency (recorded USD payouts carry their dated-FX USD equivalent).
    """
    q2, q4 = Decimal("0.01"), Decimal("0.0001")
    acc_thb = acc_nat = upc_thb = upc_nat = _ZERO
    for rnd in h.dividend_rounds or []:
        thb = _d(rnd.net_thb)
        nat = _d(rnd.net_native)
        if rnd.status == "upcoming":
            upc_thb += thb
            upc_nat += nat
        else:
            acc_thb += thb
            acc_nat += nat
    h.accumulated_dividend_thb = acc_thb.quantize(q2, rounding=ROUND_HALF_UP)
    h.accumulated_dividend_native = acc_nat.quantize(q4, rounding=ROUND_HALF_UP)
    h.upcoming_dividend_thb = upc_thb.quantize(q2, rounding=ROUND_HALF_UP)
    h.upcoming_dividend_native = upc_nat.quantize(q4, rounding=ROUND_HALF_UP)


def dividend_paid_on(rnd: DividendRound) -> str:
    """Day (YYYY-MM-DD) a dividend is paid; its ex-date when no pay date is known."""
    return str(rnd.pay_date or rnd.ex_date or "")[:10]


def dividend_counts_as_received(paid_on: str, day: str) -> bool:
    """Whether a synced dividend is taken as money received by ``day`` without the user confirming it."""
    return paid_on <= day and paid_on < DIVIDENDS_CONFIRMED_FROM


def _all_dividend_rounds(state: PortfolioState) -> List[DividendRound]:
    held = [rnd for h in state.holdings for rnd in h.dividend_rounds or []]
    return held + list(state.closed_dividend_rounds or [])


def recalc_dividends(state: PortfolioState, as_of_date: str) -> None:
    """Anti-drift: rebuild the portfolio's dividend totals from its dividend rounds.

    A round stays "upcoming" past its pay date until the user confirms the money arrived;
    only those from before that was tracked are marked received by date.
    """
    day = str(as_of_date or "").strip()[:10]
    for h in state.holdings:
        due = [r for r in h.dividend_rounds or [] if r.status == "upcoming" and dividend_counts_as_received(dividend_paid_on(r), day)]
        for rnd in due:
            rnd.status = "received"
        # A manual total is the user's own figure; leave it alone.
        if due and h.dividend_source != "manual":
            resum_holding_dividends(h)
    for rnd in state.closed_dividend_rounds:
        if dividend_counts_as_received(dividend_paid_on(rnd), day):
            rnd.status = "received"
    held = sum((_d(h.accumulated_dividend_thb or 0) for h in state.holdings), _ZERO)
    sold = sum((_d(r.net_thb) for r in state.closed_dividend_rounds if r.status == "received"), _ZERO)
    state.summary.total_accumulated_dividend = _q_money_d(held + sold)
    state.summary.passive_income_ytd = compute_passive_income_ytd(state, day)


def value_coop_at_last_purchase(h: Holding, rows: list[dict]) -> None:
    """Price cooperative shares at what the latest purchase paid, or at their cost when none is on record."""
    bought = [
        r for r in active_trade_rows(rows)
        if str(r.get("Symbol") or "").strip().upper() == h.symbol and str(r.get("Action") or "").upper() == "BUY"
    ]
    latest = max(bought, key=lambda r: str(r["Timestamp"]), default=None)
    h.current_price_thb = _d(latest["Price"]) if latest else h.avg_cost_thb
    h.current_price_usd = None
    h.price_as_of = str(latest["Timestamp"])[:10] if latest else None


def close_holding(state: PortfolioState, symbol: str, keep_dividends: bool = True) -> None:
    """Take a holding with no units left out of the portfolio, keeping the dividends it paid."""
    for h in state.holdings:
        if h.symbol == symbol and keep_dividends:
            state.closed_dividend_rounds = [*state.closed_dividend_rounds, *(h.dividend_rounds or [])]
    state.holdings = [h for h in state.holdings if h.symbol != symbol]


def resolve_dividend_withholding_rate(holding_override: Any, payout_currency: str, asset_type: str = "") -> Decimal:
    """Withholding tax rate (0..1) for one dividend: holding override first, else the default.

    The default goes by currency, except that a cooperative takes no tax off its dividends.
    """
    if holding_override is not None:
        rate = _d(holding_override)
        if _ZERO <= rate <= Decimal("1"):
            return rate
        raise ValueError(f"dividend_withholding_rate must be between 0 and 1 (got {holding_override!r})")
    if is_coop(asset_type):
        return _ZERO
    return Decimal(DEFAULT_DIVIDEND_WITHHOLDING_RATES.get(str(payout_currency or "").upper(), "0"))


def holding_cost_thb(h: Holding, fx_d: Decimal) -> Optional[Decimal]:
    """THB cost of a non-cash, non-PVD holding.

    USD: ledger-replayed ``cost_basis_thb`` (historical FX) when present, otherwise
    units x avg_cost_usd x current FX (legacy/manual holdings, flagged CURRENT_FX).
    THB: units x avg_cost_thb. None when there is no cost at all.
    """
    units_d = _d(h.units)
    if h.avg_cost_usd is not None:
        if h.cost_basis_thb is not None and _d(h.cost_basis_thb) > _ZERO:
            return _d(h.cost_basis_thb)
        return units_d * _d(h.avg_cost_usd) * fx_d
    if h.avg_cost_thb is not None:
        return units_d * _d(h.avg_cost_thb)
    return None


def recalc_holding(h: Holding, current_fx: float) -> None:
    """คำนวณ market_value_thb และ unrealized_pnl_percent ให้ holding 1 ตัวด้วย Decimal."""
    fx_d = _d(current_fx)
    h.valuation_status = None
    h.cost_basis_source = None
    if h.asset_type == "PVD" and h.pvd_valuation is not None:
        valuation = h.pvd_valuation
        adjusted_market_value = valuation.statement_market_value + valuation.reconciliation_adjustment
        h.units = valuation.units
        h.current_price_thb = valuation.statement_nav
        h.avg_cost_thb = (
            (valuation.cost_basis / valuation.units).quantize(PRICE_QUANTUM, rounding=ROUND_HALF_UP)
            if valuation.units
            else _ZERO
        )
        h.market_value_thb = _q_money_d(adjusted_market_value)
        h.unrealized_pnl_percent = (
            _q_pct(((adjusted_market_value - valuation.cost_basis) / valuation.cost_basis) * _HUNDRED)
            if valuation.cost_basis
            else 0.0
        )
        h.accumulated_dividend_thb = None
        return

    units_d = _d(h.units)
    if h.asset_type == "Cash":
        if h.symbol == CASH_USD_SYMBOL:
            h.market_value_thb = _q_money_d(units_d * fx_d)
        else:
            h.market_value_thb = _q_money_d(units_d)
        h.unrealized_pnl_percent = None
        h.accumulated_dividend_thb = None
        return

    if h.avg_cost_usd is not None and h.current_price_usd is not None:
        cur_usd = _d(h.current_price_usd)
        mv_d = units_d * cur_usd * fx_d
        h.market_value_thb = _q_money_d(mv_d)
        if h.cost_basis_thb is None or _d(h.cost_basis_thb) <= _ZERO:
            h.cost_basis_source = "CURRENT_FX"
        cost_thb = holding_cost_thb(h, fx_d) or _ZERO
        # THB return incl. currency effect, consistent with unrealized_pnl_value (C2).
        h.unrealized_pnl_percent = (
            _q_pct(((mv_d - cost_thb) / cost_thb) * _HUNDRED)
            if cost_thb != _ZERO
            else 0.0
        )
    elif h.avg_cost_thb is not None and h.current_price_thb is not None:
        avg_thb = _d(h.avg_cost_thb)
        cur_thb = _d(h.current_price_thb)
        h.market_value_thb = _q_money_d(units_d * cur_thb)
        h.unrealized_pnl_percent = (
            _q_pct(((cur_thb - avg_thb) / avg_thb) * _HUNDRED)
            if avg_thb != _ZERO
            else 0.0
        )
    else:
        # No price -> no guessed value. Flag live positions so NAV consumers/UI know the total is incomplete.
        h.market_value_thb = 0.0
        h.unrealized_pnl_percent = None
        if units_d != _ZERO and h.status == "active":
            log.warning(
                "[VALUATION] | %s missing current price | excluded from NAV (valuation_status=MISSING_PRICE)",
                h.symbol,
            )
            h.valuation_status = "MISSING_PRICE"


def compute_total_cost(state: PortfolioState, current_fx: float) -> float:
    """รวมต้นทุนทุก holding ใน THB ด้วย Decimal (float for legacy callers; see compute_total_cost_d)."""
    return float(compute_total_cost_d(state, current_fx))


def compute_total_cost_d(state: PortfolioState, current_fx: Any) -> Decimal:
    """รวมต้นทุนทุก holding ใน THB ด้วย Decimal."""
    fx_d = _d(current_fx)
    total = _ZERO
    for h in state.holdings:
        if h.asset_type == "PVD" and h.pvd_valuation is not None:
            total += h.pvd_valuation.cost_basis
            continue
        units_d = _d(h.units)
        if h.asset_type == "Cash":
            if h.symbol == CASH_USD_SYMBOL:
                total += units_d * fx_d
            else:
                total += units_d
            continue
        if h.avg_cost_usd is not None and h.current_price_usd is not None:
            total += holding_cost_thb(h, fx_d) or _ZERO
        elif h.avg_cost_thb is not None and h.current_price_thb is not None:
            total += units_d * _d(h.avg_cost_thb)
    return _q_money_d(total)


def recalc_summary(state: PortfolioState, current_fx: float) -> None:
    """รวม total_value_thb และ total_unrealized_profit จาก holdings ด้วย Decimal."""
    fx_d = _d(current_fx)
    total_value = _ZERO
    total_unrealized = _ZERO

    for h in state.holdings:
        total_value += _d(h.market_value_thb)
        if h.asset_type == "Cash":
            continue
        if h.asset_type == "PVD" and h.pvd_valuation is not None:
            total_unrealized += (
                h.pvd_valuation.statement_market_value
                + h.pvd_valuation.reconciliation_adjustment
                - h.pvd_valuation.cost_basis
            )
            continue
        units_d = _d(h.units)
        if h.avg_cost_usd is not None and h.current_price_usd is not None:
            total_unrealized += units_d * _d(h.current_price_usd) * fx_d - (holding_cost_thb(h, fx_d) or _ZERO)
        elif h.avg_cost_thb is not None and h.current_price_thb is not None:
            total_unrealized += (_d(h.current_price_thb) - _d(h.avg_cost_thb)) * units_d

    state.summary.total_value_thb = _q_money_d(total_value)
    state.summary.missing_price_symbols = sorted(
        h.symbol for h in state.holdings if h.valuation_status == "MISSING_PRICE"
    )
    state.summary.total_cost_basis_thb = compute_total_cost_d(state, current_fx)
    state.summary.total_unrealized_profit = _q_money_d(total_unrealized)


def _at_todays_price(fresh: Decimal, fetched: Optional[float]) -> float:
    """``fresh``, unless it is so far from Yahoo's own ratio that the two inputs are in different currencies."""
    if fetched and not (Decimal("0.5") < fresh / _d(fetched) < Decimal("2")):
        return fetched
    return _q_pct(fresh)


def _recalc_price_ratios(h: Holding) -> None:
    """P/E and dividend yield at the price of today; company figures are fetched less often than prices."""
    price = _d(h.current_price_usd if h.avg_cost_usd is not None else h.current_price_thb)
    if h.eps is not None and _d(h.eps) <= _ZERO:
        h.pe_ratio = None
    if price <= _ZERO:
        return
    if h.eps is not None and _d(h.eps) > _ZERO:
        h.pe_ratio = _at_todays_price(price / _d(h.eps), h.pe_ratio)
    if h.dividend_per_share is not None:
        h.dividend_yield = _at_todays_price(_d(h.dividend_per_share) / price * _HUNDRED, h.dividend_yield)


def recalc_fundamentals_derived(state: PortfolioState) -> None:
    """คำนวณ derived fundamentals/metrics ให้ทุก holding ด้วย Decimal."""
    fx_d = _d(state.fx_rates.get("USDTHB", 0.0) or 0.0)
    for h in state.holdings:
        if h.asset_type == "Cash":
            setattr(h, "market_cap_tier", "N/A")
            setattr(h, "yield_on_cost", None)
            setattr(h, "unrealized_pnl_value", 0.0)
            if h.bucket_id is None:
                h.bucket_id = "cash"
            continue

        if h.asset_type == "PVD" and h.pvd_valuation is not None:
            setattr(h, "market_cap_tier", "N/A")
            setattr(h, "yield_on_cost", None)
            setattr(
                h,
                "unrealized_pnl_value",
                _q_money(
                    h.pvd_valuation.statement_market_value
                    + h.pvd_valuation.reconciliation_adjustment
                    - h.pvd_valuation.cost_basis
                ),
            )
            h.dividend_rounds = []
            h.accumulated_dividend_thb = None
            h.upcoming_dividend_thb = None
            continue

        _recalc_price_ratios(h)

        # Market cap tier
        mcap = getattr(h, "market_cap_value", None)
        if mcap is not None and isinstance(mcap, (int, float, Decimal)) and not isinstance(mcap, bool) and mcap > 0:
            if mcap >= MARKET_CAP_MEGA_USD:
                setattr(h, "market_cap_tier", "Mega")
            elif mcap >= MARKET_CAP_LARGE_USD:
                setattr(h, "market_cap_tier", "Large")
            elif mcap >= MARKET_CAP_MID_USD:
                setattr(h, "market_cap_tier", "Mid")
            else:
                setattr(h, "market_cap_tier", "Small")
        else:
            setattr(h, "market_cap_tier", "N/A")

        # Yield on cost (Decimal)
        div_rate = getattr(h, "dividend_per_share", None)
        if div_rate is not None and isinstance(div_rate, (int, float, Decimal)) and not isinstance(div_rate, bool) and _d(div_rate) >= _ZERO:
            div_d = _d(div_rate)
            if h.avg_cost_usd is not None and _d(h.avg_cost_usd) > _ZERO:
                setattr(h, "yield_on_cost", _q_pct((div_d / _d(h.avg_cost_usd)) * _HUNDRED))
            elif h.avg_cost_thb is not None and _d(h.avg_cost_thb) > _ZERO:
                setattr(h, "yield_on_cost", _q_pct((div_d / _d(h.avg_cost_thb)) * _HUNDRED))
            else:
                setattr(h, "yield_on_cost", None)
        else:
            setattr(h, "yield_on_cost", None)

        # Unrealized PnL Value (THB)
        units_d = _d(h.units)
        mv_d = _d(h.market_value_thb)
        if h.avg_cost_usd is not None and h.current_price_usd is not None:
            cost_thb = holding_cost_thb(h, fx_d) or _ZERO
            setattr(h, "unrealized_pnl_value", _q_money(mv_d - cost_thb))
        elif h.avg_cost_thb is not None and h.current_price_thb is not None:
            cost_thb = units_d * _d(h.avg_cost_thb)
            setattr(h, "unrealized_pnl_value", _q_money(mv_d - cost_thb))
        else:
            setattr(h, "unrealized_pnl_value", None)


def usd_exposed_symbols(state: PortfolioState) -> List[str]:
    """Symbols whose THB value depends on USD/THB: non-zero CASH_USD or USD-cost holdings."""
    return [
        h.symbol
        for h in state.holdings
        if (h.symbol == CASH_USD_SYMBOL and _d(h.units) != _ZERO)
        or (h.asset_type != "Cash" and h.avg_cost_usd is not None and _d(h.units) != _ZERO)
    ]


def valuation_fx(state: PortfolioState) -> float:
    """USD/THB rate to value the portfolio with.

    Returns the stored rate when valid. A THB-only portfolio needs no rate and gets 0.0;
    a portfolio with USD exposure and no valid rate raises (fail-closed, never a guessed rate).
    """
    try:
        current_fx = float(state.fx_rates.get("USDTHB") or 0.0)
    except (TypeError, ValueError):
        current_fx = 0.0
    if current_fx > 0:
        return current_fx
    usd_exposed = usd_exposed_symbols(state)
    if usd_exposed:
        raise ValueError(
            "fx_rates.USDTHB missing or invalid — cannot value USD positions "
            f"({', '.join(usd_exposed[:5])}); update the USD/THB rate first"
        )
    return 0.0


def seed_fx_if_missing(state: PortfolioState, rate: Any) -> bool:
    """Store ``rate`` as the portfolio USD/THB rate only when none is stored yet.

    ``rate`` must be a real rate (user-supplied or market historical/live) — never a fallback.
    Lets a new portfolio take its first USD transaction without an invented default;
    the next price refresh replaces it with the live rate.
    """
    current = _d(state.fx_rates.get("USDTHB"))
    candidate = _d(rate)
    if current > _ZERO or candidate <= _ZERO:
        return False
    state.fx_rates["USDTHB"] = float(candidate)
    return True


def recalc_all(state: PortfolioState) -> None:
    """Anti-Drift: คำนวณใหม่ทั้งหมดโดยใช้ fx_rates.USDTHB ปัจจุบันของพอร์ต."""
    current_fx = valuation_fx(state)
    for h in state.holdings:
        recalc_holding(h, current_fx)
    recalc_summary(state, current_fx)
    recalc_fundamentals_derived(state)
    recalc_dividends(state, _now_iso())


def compute_allocation_breakdown(
    state: PortfolioState, group_by: Literal["asset_type", "currency"] = "asset_type"
) -> List[Dict]:
    """คำนวณ Breakdown การจัดสรรสินทรัพย์ตาม asset_type หรือ currency ด้วย Decimal."""
    recalc_all(state)
    total_nav = _d(state.summary.total_value_thb)

    buckets: Dict[str, Dict] = {}
    for h in state.holdings:
        key = h.asset_type if group_by == "asset_type" else calc_holding_currency(h)
        b = buckets.setdefault(key, {"value_thb": _ZERO, "count": 0})
        b["value_thb"] += _d(h.market_value_thb)
        b["count"] += 1

    breakdown = [
        {
            "group": k,
            "value_thb": _q_money(v["value_thb"]),
            "pct": _q_pct((v["value_thb"] / total_nav) * _HUNDRED) if total_nav > _ZERO else 0.0,
            "count": v["count"],
        }
        for k, v in buckets.items()
    ]
    breakdown.sort(key=lambda x: x["value_thb"], reverse=True)
    return breakdown


def compute_target_allocation_variance(
    state: PortfolioState
) -> Tuple[List[Dict], Optional[str]]:
    """คำนวณเปรียบเทียบ Target Allocation กับ Actual Allocation ปัจจุบันด้วย Decimal."""
    recalc_all(state)
    total_nav = _d(state.summary.total_value_thb)

    bucket_values: Dict[str, Decimal] = {}
    unassigned_thb = _ZERO
    # A bucket that is not in the plan (cash falls back to "cash") has no row of its own.
    planned = {t.bucket_id for t in state.allocation_targets}

    for h in state.holdings:
        mv_d = _d(h.market_value_thb)
        if h.bucket_id in planned:
            bucket_values[h.bucket_id] = bucket_values.get(h.bucket_id, _ZERO) + mv_d
        else:
            unassigned_thb += mv_d

    total_target_pct = sum((_d(t.target_percent) for t in state.allocation_targets), _ZERO)
    warning_flag: Optional[str] = None
    if abs(total_target_pct - _HUNDRED) > Decimal("0.01"):
        warning_flag = f"ผลรวมเป้าหมาย ({float(total_target_pct):.1f}%) ไม่เท่ากับ 100%"

    summaries = []
    for t in state.allocation_targets:
        actual_thb = bucket_values.get(t.bucket_id, _ZERO)
        actual_pct_d = ((actual_thb / total_nav) * _HUNDRED).quantize(_PCT_QUANTUM, rounding=ROUND_HALF_UP) if total_nav > _ZERO else _ZERO
        variance_d = (actual_pct_d - _d(t.target_percent)).quantize(_PCT_QUANTUM, rounding=ROUND_HALF_UP)

        summaries.append({
            "bucket_id": t.bucket_id,
            "name": t.name,
            "target_percent": t.target_percent,
            "actual_value_thb": _q_money(actual_thb),
            "actual_percent": float(actual_pct_d),
            "variance": float(variance_d),
            "color": t.color,
        })

    if unassigned_thb > _d(_FLOAT_EPS):
        actual_pct_d = ((unassigned_thb / total_nav) * _HUNDRED).quantize(_PCT_QUANTUM, rounding=ROUND_HALF_UP) if total_nav > _ZERO else _ZERO
        summaries.append({
            "bucket_id": "unassigned",
            "name": "Unassigned",
            "target_percent": 0.0,
            "actual_value_thb": _q_money(unassigned_thb),
            "actual_percent": float(actual_pct_d),
            "variance": float(actual_pct_d),
            "color": "#64748B",
        })

    return summaries, warning_flag


def simulate_bucket_shares(state: PortfolioState, shares_pct: Dict[str, Decimal]) -> Dict:
    """Baht to move in or out of each bucket to reach the given shares. Nothing is stored.

    Shares are of the money already sorted into buckets; the rest stays where it is.
    Money in always equals money out, to the satang.
    """
    summaries, _ = compute_target_allocation_variance(state)
    actual = {s["bucket_id"]: _d(s["actual_value_thb"]) for s in summaries if s["bucket_id"] != "unassigned"}
    if set(shares_pct) != set(actual):
        raise ValueError("ต้องระบุสัดส่วนให้ครบทุก Bucket ของพอร์ต")
    if any(share < _ZERO for share in shares_pct.values()):
        raise ValueError("สัดส่วนต้องไม่ติดลบ")
    total_pct = sum(shares_pct.values(), _ZERO)
    if abs(total_pct - _HUNDRED) > _d(ALLOCATION_SUM_TOLERANCE_PCT):
        raise ValueError(f"ผลรวมสัดส่วน ({total_pct:.2f}%) ต้องเท่ากับ 100%")
    pool = sum(actual.values(), _ZERO)
    if pool <= _ZERO:
        raise ValueError("พอร์ตนี้ยังไม่มีมูลค่าให้ลองปรับ")

    wanted = {b: quantize_decimal(pool * share / _HUNDRED, MONEY_QUANTUM) for b, share in shares_pct.items()}
    largest = max(wanted, key=lambda b: wanted[b])
    wanted[largest] += pool - sum(wanted.values(), _ZERO)

    held = [h for h in state.holdings if h.bucket_id in actual and _d(h.market_value_thb) > _ZERO]
    pvd = [h for h in held if h.asset_type == "PVD"]
    changes = {b: wanted[b] - actual[b] for b in actual}
    return {
        "total_thb": pool,
        "left_out_thb": max(_ZERO, quantize_decimal(_d(state.summary.total_value_thb), MONEY_QUANTUM) - pool),
        "moved_thb": sum((c for c in changes.values() if c > _ZERO), _ZERO),
        "pvd": "none" if not pvd else "only" if len(pvd) == len(held) else "mixed",
        "buckets": [
            {"bucket_id": b, "share_pct": shares_pct[b], "value_thb": wanted[b], "change_thb": changes[b]} for b in actual
        ],
    }


def _replay_symbol_trades(
    trades_rows: list[dict],
    symbol: str,
    currency: str,
) -> tuple[list[dict], float, float, float]:
    """Pure helper to replay all trades for a specific symbol chronologically.

    Args:
        trades_rows: List of dicts representing transactions for this symbol.
        symbol: Asset ticker symbol.
        currency: 'THB' or 'USD'.

    Returns:
        tuple of (updated_rows, final_units, final_avg_cost, total_realized_pnl_thb)

    Raises:
        ValueError: If cumulative units held drop below zero at any point.
    """
    rows, units, avg, realized, _ = replay_symbol_ledger(trades_rows, symbol, currency)
    return rows, float(units), float(avg), float(realized)


def replay_symbol_ledger(
    trades_rows: list[dict],
    symbol: str,
    currency: str,
) -> tuple[list[dict], Decimal, Decimal, Decimal, Decimal]:
    """Replay one symbol chronologically, tracking cost in native currency AND in THB.

    THB cost uses each BUY's own FX (historical), so a USD SELL's realized P/L in THB
    includes the currency gain/loss (C1):
        realized_thb = Net proceeds x FX(sell) - avg_cost_thb x units
    and the FX part (realized_thb - realized_native x FX(sell)) is written to
    ``Realized_FX_PnL_THB``.

    Returns:
        (updated_rows, final_units, final_avg_cost_native, total_realized_pnl_thb,
         remaining_cost_basis_thb)
    """
    sorted_rows = sorted(trades_rows, key=lambda r: str(r.get("Timestamp") or ""))
    voided_tx_ids = {
        str(r.get("Related_Transaction_ID") or "").strip()
        for r in sorted_rows
        if r.get("Related_Transaction_ID") and str(r.get("Action") or "").strip().upper().startswith("VOID_")
    }

    units_held_dec = Decimal("0.0")
    cumulative_cost_native_dec = Decimal("0.0")
    avg_cost_native_dec = Decimal("0.0")
    cumulative_cost_thb_dec = Decimal("0.0")
    total_realized_pnl_thb_dec = Decimal("0.0")
    updated_rows: list[dict] = []

    for row in sorted_rows:
        r = dict(row)
        tx_id = str(r.get("Transaction_ID") or "").strip()
        action = str(r.get("Action") or "BUY").strip().upper()

        # Handle non-destructive void/reversal pairing:
        # Rows that were voided or are reversal records have 0 economic impact on holdings
        is_reversal = action.startswith("VOID_") or action == "REVERSAL"
        is_voided = bool(tx_id and tx_id in voided_tx_ids)
        if is_reversal or is_voided:
            r["Cost_THB"] = "0.00"
            r["Realized_PnL_THB"] = "0.00"
            r["Realized_FX_PnL_THB"] = ""
            updated_rows.append(r)
            continue

        try:
            units = Decimal(str(r.get("Units") or 0.0))
        except (ValueError, TypeError):
            units = Decimal("0.0")
        try:
            price = Decimal(str(r.get("Price") or 0.0))
        except (ValueError, TypeError):
            price = Decimal("0.0")

        fx_raw = r.get("FX_Rate")
        fx_rate = Decimal(str(fx_raw)) if fx_raw is not None and str(fx_raw).strip() != "" else None
        if currency == "USD" and action in ("BUY", "SELL") and (fx_rate is None or not fx_rate.is_finite() or fx_rate <= 0):
            raise ValueError(
                f"Replay failed for {symbol}: USD {action} transaction '{tx_id or r.get('Timestamp')}' "
                "has no valid FX_Rate — THB cost/P&L cannot be computed "
                "(run scripts/backfill_usd_fx_rates.py or edit the transaction's fx_rate)"
            )

        if action == "BUY":
            # If Net_Amount is recorded (e.g. Dime imports with fees), use it for cost basis
            net_amt_raw = r.get("Net_Amount")
            if net_amt_raw is not None and str(net_amt_raw).strip() != "":
                try:
                    amount_native = Decimal(str(net_amt_raw))
                except (ValueError, TypeError):
                    amount_native = units * price
            else:
                amount_native = units * price

            cumulative_cost_native_dec += amount_native
            units_held_dec += units
            avg_cost_native_dec = (
                (cumulative_cost_native_dec / units_held_dec)
                if units_held_dec > Decimal("1e-7")
                else Decimal("0.0")
            )
            cost_thb = amount_native * fx_rate if currency == "USD" and fx_rate is not None else amount_native
            cumulative_cost_thb_dec += cost_thb

            r["Cost_THB"] = f"{cost_thb:.2f}"
            r["Realized_PnL_THB"] = ""
            r["Realized_FX_PnL_THB"] = ""
            r["Units"] = f"{units:g}"
            # Preserve full precision price string if available
            r["Price"] = str(r.get("Price") or f"{price:.2f}")
            updated_rows.append(r)

        elif action == "PVD_SNAPSHOT":
            # A PVD row represents a complete statement target. It is never a
            # cash-moving purchase and must not be accumulated like BUY.
            try:
                target_units = Decimal(str(r.get("Units") or 0))
                target_cost = Decimal(str(r.get("Cost_THB") or 0))
            except Exception as exc:
                raise ValueError(f"Invalid PVD snapshot row for {symbol}: {exc}") from exc
            if target_units < 0 or target_cost < 0:
                raise ValueError(f"Negative PVD snapshot for {symbol}")
            units_held_dec = target_units
            cumulative_cost_native_dec = target_cost
            cumulative_cost_thb_dec = target_cost
            avg_cost_native_dec = target_cost / target_units if target_units else Decimal("0")
            total_realized_pnl_thb_dec = Decimal("0")
            r["Realized_PnL_THB"] = ""
            updated_rows.append(r)

        elif action == "SELL":
            if units > units_held_dec + Decimal("1e-6"):
                raise ValueError(
                    f"Replay failed for {symbol}: Insufficient units to sell at {r.get('Timestamp')} "
                    f"(held: {units_held_dec:g}, tried to sell: {units:g})"
                )

            proceeds_native = units * price
            net_amt_raw = r.get("Net_Amount")
            if net_amt_raw is not None and str(net_amt_raw).strip() != "":
                try:
                    proceeds_native = Decimal(str(net_amt_raw))
                except (ValueError, TypeError, InvalidOperation):
                    proceeds_native = units * price
            realized_native = proceeds_native - (avg_cost_native_dec * units)

            avg_cost_thb_dec = (
                cumulative_cost_thb_dec / units_held_dec if units_held_dec > Decimal("1e-7") else Decimal("0")
            )
            cost_thb = avg_cost_thb_dec * units
            if currency == "USD":
                realized_thb = proceeds_native * fx_rate - cost_thb
                realized_fx_thb = realized_thb - realized_native * fx_rate
            else:
                realized_thb = realized_native
                realized_fx_thb = None

            units_held_dec = max(Decimal("0.0"), units_held_dec - units)
            cumulative_cost_native_dec = units_held_dec * avg_cost_native_dec
            cumulative_cost_thb_dec = units_held_dec * avg_cost_thb_dec
            total_realized_pnl_thb_dec += realized_thb

            r["Cost_THB"] = f"{cost_thb:.2f}"
            r["Realized_PnL_THB"] = f"{realized_thb:.2f}"
            r["Realized_FX_PnL_THB"] = f"{realized_fx_thb:.2f}" if realized_fx_thb is not None else ""
            r["Units"] = f"{units:g}"
            r["Price"] = str(r.get("Price") or f"{price:.2f}")
            updated_rows.append(r)

        else:
            updated_rows.append(r)

    return (
        updated_rows,
        units_held_dec,
        quantize_decimal(avg_cost_native_dec, PRICE_QUANTUM),
        quantize_decimal(total_realized_pnl_thb_dec, MONEY_QUANTUM),
        quantize_decimal(cumulative_cost_thb_dec, MONEY_QUANTUM) if units_held_dec > Decimal("1e-7") else _ZERO,
    )


def assert_ledger_backs_holding(
    sym_rows: list[dict],
    symbol: str,
    currency: str,
    holding: Optional[Holding],
) -> None:
    """Refuse a ledger-only replay when the ledger does not explain the current holding.

    Void / edit / batch import rebuild a holding purely from its ledger rows. If the
    holding carries units the ledger never recorded (manual import, pre-ledger history),
    that rebuild would silently overwrite or delete them. Call this with the symbol's
    rows *before* the mutation; it raises unless replaying them gives the held units.

    Raises:
        ValueError: when the pre-mutation replay disagrees with the held units.
    """
    held = _d(holding.units) if holding is not None and holding.status == "active" else _ZERO
    try:
        _, ledger_units, *_ = replay_symbol_ledger([dict(r) for r in sym_rows], symbol, currency)
    except ValueError as exc:
        raise ValueError(f"ledger ของ {symbol} replay ไม่ได้ ({exc}) — reconcile ก่อน") from exc
    if abs(_d(ledger_units) - held) > _DEC_EPS:
        raise ValueError(
            f"ledger ของ {symbol} มี {ledger_units:f} หน่วย แต่ holding มี {held:f} หน่วย "
            "— reconcile ก่อน (การ replay จะเขียนทับหน่วยที่ไม่ได้มาจาก ledger)"
        )


def active_trade_rows(rows: list[dict]) -> list[dict]:
    """Return ledger rows with economic effect: drops reversal rows and the rows they void.

    A row is voided when a later row with Action ``VOID_*`` (or ``REVERSAL``) points at its
    Transaction_ID through Related_Transaction_ID.
    """
    voided_ids: set[str] = set()
    for r in rows:
        act = str(r.get("Action") or r.get("action") or "").strip().upper()
        rel_id = str(r.get("Related_Transaction_ID") or r.get("related_transaction_id") or "").strip()
        if (act.startswith("VOID_") or act == "REVERSAL") and rel_id:
            voided_ids.add(rel_id)
    active: list[dict] = []
    for r in rows:
        act = str(r.get("Action") or r.get("action") or "").strip().upper()
        tx_id = str(r.get("Transaction_ID") or r.get("transaction_id") or "").strip()
        if act.startswith("VOID_") or act == "REVERSAL" or (tx_id and tx_id in voided_ids):
            continue
        active.append(r)
    return active


def iso_year(iso_date: str, field: str) -> int:
    from datetime import date as _date

    try:
        return _date.fromisoformat(str(iso_date)[:10]).year
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD...), got {iso_date!r}") from None


def compute_passive_income_ytd(state: PortfolioState, as_of_date: str) -> Decimal:
    """Re-sum the passive income (THB) paid in the calendar year of ``as_of_date``.

    Counts the income the user recorded plus every dividend already paid, including those of
    shares since sold. A dividend the user recorded is also a round, so it is counted once,
    from its income record.
    """
    day = str(as_of_date or "").strip()[:10]
    year = day[:4]
    records = state.income_records or []
    total = sum((_d(r.amount_thb) for r in records if r.date[:4] == year), _ZERO)
    record_ids = {r.income_id for r in records}
    for rnd in _all_dividend_rounds(state):
        paid = dividend_paid_on(rnd)
        if rnd.status == "upcoming" or rnd.income_id in record_ids or not paid or paid > day:
            continue
        if paid[:4] == year:
            total += _d(rnd.net_thb)
    return _q_money_d(total)


def compute_realized_pnl_ytd(rows: list[dict], as_of_date: str) -> Decimal:
    """Re-sum realized P/L (THB) of active ledger rows dated in the calendar year of ``as_of_date``.

    Always a full re-sum from the ledger (never a running delta), so every mutation path
    produces the same figure and the value resets when the calendar year changes.

    Args:
        rows: All ledger rows of the portfolio (any symbol).
        as_of_date: ISO date/timestamp whose year defines "year to date" (e.g. "2026-12-17").
    """
    as_of_day = str(as_of_date or "").strip()[:10]
    year = as_of_day[:4]
    return _sum_realized(rows, f"{year}-01-01", as_of_day)


def compute_realized_pnl_total(rows: list[dict], as_of_date: str) -> Decimal:
    """Re-sum realized P/L (THB) of all active ledger rows up to and including ``as_of_date``."""
    return _sum_realized(rows, "", str(as_of_date or "").strip()[:10])


def _sum_realized(rows: list[dict], first_day: str, last_day: str) -> Decimal:
    total = _ZERO
    for r in active_trade_rows(rows):
        day = str(r.get("Timestamp") or r.get("timestamp") or "").strip()[:10]
        if first_day <= day <= last_day:
            total += _d(r.get("Realized_PnL_THB") or r.get("realized_pnl_thb"))
    return _q_money_d(total)


def extract_active_ledger_identities(
    rows: list[dict],
) -> dict[tuple[str, str], dict]:
    """Extract active (non-voided, non-reversal) transactions keyed by (Confirmation_No, Order_ID).

    Any transaction row that has been voided by a subsequent reversal row (identified by
    Action starting with 'VOID_' referencing the original Transaction_ID via Related_Transaction_ID)
    is excluded. The reversal row itself is also excluded.

    This ensures that when a transaction is deleted/voided from the portfolio, its natural
    identity is considered vacated, allowing it to be safely re-imported from trade confirmations.
    """
    voided_target_ids: set[str] = set()
    for r in rows:
        act = str(r.get("Action") or "").strip().upper()
        rel_id = str(r.get("Related_Transaction_ID") or "").strip()
        if (act.startswith("VOID_") or act == "REVERSAL") and rel_id:
            voided_target_ids.add(rel_id)

    active_map: dict[tuple[str, str], dict] = {}
    for r in rows:
        if not r:
            continue
        tx_id = str(r.get("Transaction_ID") or "").strip()
        act = str(r.get("Action") or "").strip().upper()

        # Skip reversal records and original records that were voided
        if act.startswith("VOID_") or act == "REVERSAL" or (tx_id and tx_id in voided_target_ids):
            continue

        c_no = str(r.get("Confirmation_No") or "").strip()
        o_id = str(r.get("Order_ID") or "").strip()
        if c_no and o_id:
            active_map[(c_no, o_id)] = dict(r)

    return active_map
