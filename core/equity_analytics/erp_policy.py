"""US equity risk premium policy for CAPM discounting.

Architecture Layer: core/equity_analytics (pure domain, Decimal only).

The Fed-model yield gap (1/Forward P/E − 10Y) is a market-richness signal, not a
CAPM premium, so it must never be used as the ERP. Until a live implied-ERP feed
exists, the cost of equity uses Damodaran's published monthly implied ERP, carried
with its publication date so staleness is visible.
"""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Optional

# Damodaran, "Implied ERP on December 1, 2026 = 4.62% (Trailing 12 month, with adjusted payout)",
# pages.stern.nyu.edu/~adamodar/New_Home_Page/home.htm, read 2026-12-19.
US_IMPLIED_ERP_PCT = Decimal("4.62")
US_IMPLIED_ERP_AS_OF = date(2026, 12, 1)
US_IMPLIED_ERP_SOURCE = "damodaran_implied_erp"
ERP_POLICY_MAX_AGE_DAYS = 60


@dataclass(frozen=True)
class ErpPolicy:
    erp_pct: Decimal
    as_of: date
    source: str
    is_stale: bool

    @property
    def reference_id(self) -> str:
        return f"erp_policy:{self.source}_{self.as_of.isoformat()}"


def us_erp_policy(today: Optional[date] = None) -> ErpPolicy:
    """Returns the US implied ERP policy value and whether it is older than the allowed age."""
    ref_day = today or date.today()
    age_days = (ref_day - US_IMPLIED_ERP_AS_OF).days
    return ErpPolicy(
        erp_pct=US_IMPLIED_ERP_PCT,
        as_of=US_IMPLIED_ERP_AS_OF,
        source=US_IMPLIED_ERP_SOURCE,
        is_stale=age_days > ERP_POLICY_MAX_AGE_DAYS,
    )


# Damodaran "Country Default Spreads and Risk Premiums" (last updated 2026-01-05): Thailand, Moody's
# Baa1, adjusted default spread 1.36 %, country risk premium 2.07 % (total ERP 6.30 % on a 4.23 %
# mature-market base). Refresh each January with the country table.
TH_COUNTRY_RISK_PREMIUM_PCT = Decimal("2.07")
TH_COUNTRY_RISK_PREMIUM_AS_OF = date(2026, 1, 5)
