"""Pure domain constants for portfolio management (Zero IO / Zero filesystem paths)."""
from decimal import Decimal

CASH_THB_SYMBOL = "CASH_THB"
CASH_USD_SYMBOL = "CASH_USD"
_CASH_SYMBOLS = (CASH_THB_SYMBOL, CASH_USD_SYMBOL)
# Back-compat alias
CASH_SYMBOL = CASH_THB_SYMBOL

_FLOAT_EPS = 1e-6
_DEC_EPS = Decimal(str(_FLOAT_EPS))  # same tolerance for Decimal quantities (B2)
_MONEY_DP = 2
_COST_DP = 6
_PCT_DP = 2

# Single tolerance for "allocation targets must sum to 100%" across backend and UI
# (frontend mirror: web/src/lib/allocationTolerance.ts).
ALLOCATION_SUM_TOLERANCE_PCT = 0.01

# Default dividend withholding tax by payout currency (C4). A holding can override it with
# Holding.dividend_withholding_rate (e.g. a fund that pays gross, or a treaty rate).
DEFAULT_DIVIDEND_WITHHOLDING_RATES = {"THB": "0.10", "USD": "0.15"}

# Dividends paid from this day on wait for the user to confirm the money arrived. Earlier ones
# were never tracked against cash, so they count as already in it.
DIVIDENDS_CONFIRMED_FROM = "2026-12-27"

# Kind of a deposit or withdrawal put on record long after the day: it is in the cash already, so it moves none.
HISTORY_ONLY_FLOW = "HISTORY_ONLY"

FUNDAMENTALS_TTL_SECONDS = 20 * 3600  # under a day, so the daily refresh never skips a morning
MARKET_CAP_MEGA_USD = 200_000_000_000
MARKET_CAP_LARGE_USD = 10_000_000_000
MARKET_CAP_MID_USD = 2_000_000_000

_EDITABLE_HOLDING_FIELDS = ("units", "avg_cost", "accumulated_dividend_thb", "asset_type")
_TOP_LEVEL_KEY_ORDER = (
    "schema_version",
    "doc_type",
    "last_updated",
    "base_currency",
    "summary",
    "fx_rates",
    "allocation_targets",
    "holdings",
)
