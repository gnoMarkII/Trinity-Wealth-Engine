"""One currency, one share count and one price, before anything is worked out from them."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional, Tuple

from core.equity_analytics.bank_value import Lender
from core.equity_analytics.company_facts import CompanyFacts, check_share_count, checked_book_value, ev_to_ebitda
from core.equity_analytics.country_risk import UNITED_STATES, country_risk_of
from core.equity_analytics.sector_policy import (
    LENDER_SECTOR, is_asset_light_financial, is_balance_sheet_sector, lends_like_a_bank,
)
from core.logger import get_logger
from schemas.micro_quant_schemas import AtomicMarketSnapshot
from tools.market.company_facts_source import read_company_facts
from tools.market.equity_analysis.inputs import Company, Prices
from tools.market.equity_analysis.numbers import to_dec, to_float
from tools.market.financial_autopsy import FinancialAutopsyPeriod, FinancialAutopsySnapshot, interest_and_profit
from tools.market.industry_beta_map import BOTTOM_UP_EXCLUDED_SECTORS
from tools.market.quant_engine import create_atomic_market_snapshot

log = get_logger(__name__)

SHARE_COUNT_CONFLICT_REASON = "จำนวนหุ้นจาก Yahoo ไม่ตรงทั้งกับงบดุลและกับกำไรต่อหุ้น จึงประเมินมูลค่าต่อหุ้นไม่ได้"
COMPANY_DATA_TOO_OLD_REASON = "ดึงข้อมูลบริษัทใหม่จาก Yahoo ไม่ได้ และของเดิมเก่าเกินกว่าจะบอกว่าหุ้นถูกหรือแพง"
SHARE_COUNT_FLAGS = {
    "conflict": "share_count_conflict:market_data",
    "partly_confirmed": "share_count_partly_confirmed:market_data",
    "unchecked": "share_count_unchecked:market_data",
}


@dataclass(frozen=True)
class Basis:
    """Money is in the currency of the share price, unless `currency_blocked`."""

    info: Dict[str, Any]
    facts: CompanyFacts
    autopsy: Optional[FinancialAutopsySnapshot]
    currency_blocked: bool
    may_judge_price: bool
    snapshot: AtomicMarketSnapshot
    snapshot_flags: List[str]
    share_count_flag: Optional[str]
    valuation_block: Optional[str]  # why there can be no value per share
    no_rating_reason: Optional[str]
    asset_light: bool  # a card network or an exchange: financial by name only
    is_lender: bool
    total_debt: Optional[float]
    cash: Optional[float]
    ebitda: Optional[float]
    minority_interest: float
    interest_expense: Optional[float]
    interest_period_ebit: Optional[float]
    pe: Optional[float]
    forward_pe: Optional[float]
    trailing_eps: Optional[float]
    forward_eps: Optional[float]
    book_value: Optional[Decimal]
    book_value_flag: Optional[str]  # where it is from, when that is not the quote
    lender: Optional[Lender]  # None also for a Thai lender that is not a bank
    pb: Optional[float]
    ev_ebitda: Optional[float]
    dividend_yield: Optional[float]  # a fraction
    flags: Tuple[str, ...]

    @property
    def sector(self) -> Optional[str]:
        return self.info.get("sector")

    @property
    def price(self) -> Optional[float]:
        return self.snapshot.analysis_price

    @property
    def market_cap(self) -> Optional[float]:
        return self.snapshot.market_cap

    @property
    def shares(self) -> Optional[float]:
        return self.snapshot.shares_outstanding

    @property
    def periods(self) -> List[FinancialAutopsyPeriod]:
        return self.autopsy.periods if self.autopsy else []

    @property
    def latest(self) -> Optional[FinancialAutopsyPeriod]:
        return self.periods[0] if self.periods else None

    @property
    def trailing(self) -> Optional[FinancialAutopsyPeriod]:
        """The last four quarters."""
        return self.autopsy.ttm_period if self.autopsy else None

    @property
    def judged_pe(self) -> Optional[float]:
        return self.pe if self.may_judge_price else None

    @property
    def roe_pct(self) -> Optional[float]:
        """That of a lender is worked out from its accounts: Yahoo's counts what belongs to outside owners (HG)."""
        if self.is_lender and self.autopsy and self.autopsy.common_return_pct is not None:
            return self.autopsy.common_return_pct
        roe = self.info.get("returnOnEquity")
        return roe * 100 if roe is not None else None

    @property
    def roe_flag(self) -> Optional[str]:
        if not self.is_lender or self.roe_pct is None or (self.autopsy and self.autopsy.common_return_pct is not None):
            return None
        return "lender_roe_from_quote:market_data"

    @property
    def dividend_yield_pct(self) -> Optional[float]:
        return self.dividend_yield * 100 if self.dividend_yield is not None else None


def _lender(company: Company, info: Mapping[str, Any]) -> Optional[Lender]:
    is_foreign, is_thai = company.currency.currencies_differ, company.market == "TH"
    # Other Thai lenders, such as those on car titles, have not been tried
    if is_thai and not is_foreign and "bank" not in (info.get("industry") or "").lower():
        return None
    accounts, quoted = company.autopsy, info.get("returnOnEquity")
    earned = accounts.common_return_pct if accounts else None
    return Lender(
        country=country_risk_of(company.currency.basis.financial_currency) if is_foreign or is_thai else UNITED_STATES,
        trades_in_dollars=is_foreign or not is_thai,
        return_pct=to_dec(earned if earned is not None else quoted * 100 if quoted is not None else None),
        average_return_pct=to_dec(accounts.common_return_average_pct) if accounts else None,
    )


def work_out_basis(company: Company, prices: Prices) -> Basis:
    info, autopsy, currency_blocked = company.info, company.autopsy, company.currency_blocked
    facts = read_company_facts(info)
    latest = autopsy.periods[0] if (autopsy and autopsy.periods) else None

    # Single Source of Truth for Price & Market Cap
    snapshot, snapshot_flags = create_atomic_market_snapshot(
        provider_symbol=company.provider_symbol, df_1y=prices.year, info=info, market=company.market,
        quote_price=prices.quote_price,
    )
    share_check = check_share_count(
        facts.whole_company_shares,
        to_dec(latest.shares_outstanding) if latest else None,
        None if currency_blocked else facts.trailing_net_income,
        facts.trailing_eps,
    )
    if share_check.status == "conflict":
        # Company value is price times this count, so neither is shown nor used.
        snapshot = snapshot.model_copy(update={
            "shares_outstanding": None, "market_cap": None, "market_cap_str": None, "market_cap_cents": None,
        })
        log.warning(
            "[SHARE COUNT] | %s | balance sheet x%.2f, earnings x%.2f | valuation withheld",
            company.provider_symbol, share_check.balance_sheet_ratio, share_check.earnings_ratio,
        )
    valuation_block = (
        f"currency_basis_unusable:{company.currency.basis.status}" if currency_blocked
        else "share_count_conflict" if share_check.status == "conflict"
        else "company_data_too_old" if not company.may_judge_price
        else None
    )
    # Withheld for a figure that is wrong, not for one that is missing: the price may not be rated on P/E either.
    no_rating_reason = {
        "share_count_conflict": SHARE_COUNT_CONFLICT_REASON, "company_data_too_old": COMPANY_DATA_TOO_OLD_REASON,
    }.get(valuation_block)

    # Lender = financial-sector name with a loan book; card networks/exchanges are valued like industrials.
    asset_light = is_asset_light_financial(company.raw_symbol)
    total_debt = to_float(facts.total_debt) or (latest.total_debt if (latest and not currency_blocked) else None)
    interest_expense, interest_period_ebit = interest_and_profit(autopsy) if latest else (info.get("interestExpense"), None)
    flags = company.flags
    if latest and not currency_blocked and not asset_light and not is_balance_sheet_sector(info.get("sector")) and lends_like_a_bank(
        *map(to_dec, (interest_expense, interest_period_ebit, total_debt, latest.current_assets, latest.total_revenue))
    ):
        # From here on every rule for lenders applies: no free cash flow value, no EV, financial peers.
        info = {**info, "sector": LENDER_SECTOR}
        flags = (*flags, f"lends_like_a_bank:{abs(interest_expense) / 1e6:.0f}:{(total_debt or 0.0) / 1e6:.0f}")
    is_lender = info.get("sector") in BOTTOM_UP_EXCLUDED_SECTORS and not asset_light

    # Book non-controlling interest from the latest balance sheet (already in trading currency).
    minority_interest = (
        float(latest.minority_interest)
        if (latest and latest.minority_interest and latest.minority_interest > 0 and not currency_blocked)
        else 0.0
    )
    book_value, book_value_from_accounts = checked_book_value(
        facts.book_value_per_share, facts.whole_company_shares,
        to_dec(latest.stockholders_equity) if (latest and not currency_blocked) else None,
    )
    book_value_flag = "book_value_from_accounts:market_data" if book_value_from_accounts else None
    lender = _lender(company, info) if is_lender else None
    is_abroad = lender is not None and lender.country is not UNITED_STATES
    if (
        is_lender and (is_abroad or facts.book_value_per_share is None)
        and facts.whole_company_shares and not currency_blocked
    ):
        # A lender is valued by its book value, and the quote has none that can be used when the accounts are in
        # another currency: some of those are per listed share in dollars, some are not converted. That of a Thai bank
        # can hold perpetual bonds.
        common_equity = to_dec(autopsy.common_equity) if autopsy else None
        if common_equity is not None and common_equity > 0:
            book_value = common_equity / facts.whole_company_shares
            book_value_flag = "book_value_from_newest_accounts:market_data"
    pb = to_float(facts.price_to_book)
    if book_value_flag:
        pb = round(snapshot.analysis_price / float(book_value), 2) if snapshot.analysis_price else None
    if share_check.status == "conflict" or (pb is not None and pb <= 0):
        pb = None
    # A lender's or insurer's cash belongs to its customers, so it cannot be taken off the price.
    ev_ratio = None if (currency_blocked or is_lender) else ev_to_ebitda(
        to_dec(snapshot.market_cap), to_dec(total_debt), facts.cash, to_dec(minority_interest), facts.ebitda,
    )
    return Basis(
        info=info, facts=facts, autopsy=autopsy, currency_blocked=currency_blocked, may_judge_price=company.may_judge_price,
        snapshot=snapshot, snapshot_flags=snapshot_flags, share_count_flag=SHARE_COUNT_FLAGS.get(share_check.status),
        valuation_block=valuation_block, no_rating_reason=no_rating_reason, asset_light=asset_light, is_lender=is_lender,
        total_debt=total_debt, cash=to_float(facts.cash), ebitda=to_float(facts.ebitda), minority_interest=minority_interest,
        interest_expense=interest_expense, interest_period_ebit=interest_period_ebit,
        pe=to_float(facts.trailing_pe), forward_pe=to_float(facts.forward_pe),
        trailing_eps=to_float(facts.trailing_eps), forward_eps=to_float(facts.forward_eps),
        book_value=book_value, book_value_flag=book_value_flag, lender=lender, pb=pb,
        ev_ebitda=round(float(ev_ratio), 2) if ev_ratio is not None else None,
        dividend_yield=to_float(facts.dividend_yield_at(to_dec(snapshot.analysis_price))), flags=flags,
    )
