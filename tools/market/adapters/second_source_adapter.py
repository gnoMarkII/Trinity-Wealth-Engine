"""The figures that the stock analysis calculates with, and the days they were last compared with the SEC's."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
import json
import logging
from pathlib import Path
from typing import Dict, Mapping, Optional

from application.company_data.ports import CompanyDataUnavailableError
from core.company_data.models import Part
from core.equity_analytics.company_facts import MIN_EPS
from core.equity_analytics.second_source import FiguresInUse, FourQuartersInUse
from tools._atomic_io import _atomic_write_to
from tools.market.asset_resolver import resolve_asset
from tools.market.company_data.bootstrap import get_company_data
from tools.market.company_facts_source import read_company_facts
from tools.market.financial_autopsy import get_financial_autopsy

log = logging.getLogger(__name__)


def _dec(value: Optional[float]) -> Optional[Decimal]:
    return None if value is None else Decimal(str(value))


def figures_in_use(symbol: str) -> FiguresInUse:
    """Reads them the way the analysis does. Raises when the source does not answer."""
    asset = resolve_asset(symbol, market_hint="US")
    answer = get_financial_autopsy(asset)
    if answer.status == "error":
        raise TimeoutError if answer.error_code == "PROVIDER_TIMEOUT" else RuntimeError(answer.error_code)
    if answer.snapshot is None or not answer.snapshot.periods:
        return FiguresInUse()  # a fund
    company = get_company_data().get(asset.provider_symbol or symbol, Part.PROFILE)
    if company.is_old or answer.snapshot.old_parts:  # the SEC may have newer accounts by now, which is no fault of these
        raise CompanyDataUnavailableError(f"no new data for {symbol}")
    facts = read_company_facts(company.content)
    profit, by_earnings = facts.trailing_net_income, None
    if facts.one_currency and profit and facts.trailing_eps and abs(facts.trailing_eps) >= MIN_EPS:
        by_earnings = profit / facts.trailing_eps
    year, quarters = answer.snapshot.periods[0], answer.snapshot.ttm_period
    return FiguresInUse(
        currency=answer.snapshot.statement_currency,
        year_end=date.fromisoformat(year.fiscal_period_end[:10]),
        revenue=_dec(year.total_revenue),
        net_income=_dec(year.net_income),
        operating_profit=_dec(year.operating_income) if year.operating_income_is_filed else None,
        operating_cash_flow=_dec(year.operating_cash_flow),
        last_four_quarters=None if quarters is None else FourQuartersInUse(
            end=date.fromisoformat(quarters.fiscal_period_end[:10]),
            revenue=_dec(quarters.total_revenue),
            net_income=_dec(quarters.net_income),
            operating_profit=_dec(quarters.operating_income) if quarters.operating_income_is_filed else None,
            operating_cash_flow=_dec(quarters.operating_cash_flow),
        ),
        shares=facts.whole_company_shares,
        shares_by_earnings=by_earnings if by_earnings and by_earnings > 0 else None,
    )


class ComparedDaysFile:
    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> Dict[str, date]:
        """Nothing when the file is missing or damaged: comparing again costs a minute."""
        try:
            return {symbol: date.fromisoformat(day) for symbol, day in json.loads(self._path.read_text(encoding="utf-8")).items()}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            log.warning("[SECOND SOURCE] | cannot read the days: %s | comparing every stock again", type(exc).__name__)
            return {}

    def save(self, days: Mapping[str, date]) -> None:
        _atomic_write_to(self._path, json.dumps({symbol: day.isoformat() for symbol, day in sorted(days.items())}))
