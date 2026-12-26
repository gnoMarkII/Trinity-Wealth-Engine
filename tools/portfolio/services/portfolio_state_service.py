"""PortfolioStateService — CRUD Portfolio, Bucket Allocation, Reset."""
import json
from decimal import Decimal
from typing import Optional, List, Dict, Literal, Tuple

from tools.portfolio.domain.constants import ALLOCATION_SUM_TOLERANCE_PCT, _FLOAT_EPS
from tools.portfolio.domain.models import (
    PortfolioState,
    PortfolioMeta,
    AllocationTarget,
    _now_iso,
    to_decimal,
    default_allocation_targets,
)
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.calculations import (
    compute_realized_pnl_ytd,
    compute_target_allocation_variance,
    simulate_bucket_shares,
    compute_allocation_breakdown,
    recalc_all,
    recalc_dividends,
)
from tools.portfolio.domain.validator import validate_portfolio_id
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort
from tools.portfolio.ports.price_port import MarketPricePort


_PRICE_FIELDS = ("current_price_thb", "current_price_usd", "fx_rate", "price_as_of")
_FUNDAMENTAL_FIELDS = (
    "pe_ratio",
    "eps",
    "payout_ratio",
    "market_cap_value",
    "dividend_per_share",
    "dividend_yield",
    "fundamentals_updated_at",
)


def _find_holding(state: PortfolioState, symbol: str):
    return next((h for h in state.holdings if h.symbol == symbol), None)


def _merge_refreshed_market_fields(
    target: PortfolioState,
    refreshed: PortfolioState,
    *,
    merge_prices: bool,
    merge_fundamentals: bool,
) -> None:
    """Merge refreshed price/FX/fundamental fields onto the latest locked state without clobbering concurrent mutations."""
    if merge_prices:
        if refreshed.fx_rates:
            target.fx_rates.update(refreshed.fx_rates)
        target.fx_to_confirm = refreshed.fx_to_confirm
        if getattr(refreshed, "price_refresh_info", None) is not None:
            target.price_refresh_info = dict(refreshed.price_refresh_info)

    refreshed_by_sym = {h.symbol: h for h in refreshed.holdings}
    for h in target.holdings:
        src = refreshed_by_sym.get(h.symbol)
        if src is None or h.asset_type in ("Cash", "PVD") or h.symbol.upper().startswith("PVD_"):
            continue
        if merge_prices:
            for field_name in _PRICE_FIELDS:
                val = getattr(src, field_name, None)
                if val is not None:
                    setattr(h, field_name, val)
        if merge_fundamentals:
            if src.company_name is not None:
                h.company_name = src.company_name
            # A newer answer replaces the old one as a whole: a figure it lacks is gone
            if (src.fundamentals_updated_at or 0) > (h.fundamentals_updated_at or 0):
                for field_name in _FUNDAMENTAL_FIELDS:
                    setattr(h, field_name, getattr(src, field_name, None))


def _check_bucket_names(targets: List[AllocationTarget]) -> None:
    seen: set[str] = set()
    for t in targets:
        bucket_id = t.bucket_id.strip()
        if not t.name.strip():
            raise ValueError("ทุก Bucket ต้องมีชื่อ")
        if not bucket_id or bucket_id.lower() == "unassigned":
            raise ValueError(f"Bucket '{t.name.strip()}' มีรหัสที่ใช้ไม่ได้")
        if bucket_id in seen:
            raise ValueError(f"รหัส Bucket ซ้ำกัน: '{bucket_id}'")
        seen.add(bucket_id)


class PortfolioStateService:
    """Handles Portfolio lifecycle, bucket allocation, and state queries."""

    def __init__(
        self,
        repo: PortfolioRepositoryPort,
        price_provider: Optional[MarketPricePort] = None,
    ) -> None:
        self.repo = repo
        self.price_provider = price_provider

    # ------------------------------------------------------------------
    # Portfolio CRUD
    # ------------------------------------------------------------------

    def list_portfolios(self) -> List[PortfolioMeta]:
        return self.repo.list_portfolios()

    def create_portfolio(self, name: str, portfolio_id: Optional[str] = None) -> PortfolioMeta:
        return self.repo.create_portfolio(name=name, portfolio_id=portfolio_id)

    def delete_portfolio(self, portfolio_id: str) -> None:
        self.repo.delete_portfolio(portfolio_id=portfolio_id)

    def update_portfolio_name(self, portfolio_id: str, name: str) -> PortfolioMeta:
        return self.repo.rename_portfolio(portfolio_id=portfolio_id, new_name=name)

    # ------------------------------------------------------------------
    # State Queries
    # ------------------------------------------------------------------

    def _with_live_realized_ytd(self, state: PortfolioState, portfolio_id: str) -> PortfolioState:
        """Re-derive year-to-date figures at read time.

        Stored YTD figures are only rewritten on mutations, so without this they would keep
        showing last year's totals after 1 January until the first mutation of the new year:
        realized P/L is re-summed from the ledger, dividends and passive income from their rounds.
        Read-only: the next mutation persists the same values.
        """
        now = _now_iso()
        state.summary.total_realized_profit_ytd = compute_realized_pnl_ytd(
            self.repo.read_trade_log(portfolio_id), now
        )
        recalc_dividends(state, now)
        return state

    def get_structured_portfolio_state(
        self, refresh_prices: bool = False, fetch_fundamentals: bool = False, portfolio_id: str = "default"
    ) -> PortfolioState:
        pid = validate_portfolio_id(portfolio_id)
        if refresh_prices or fetch_fundamentals:
            # Perform slow market/fundamental network I/O OUTSIDE the portfolio file lock
            # so concurrent readers (goals, allocations, watchlist) never time out.
            snapshot = self.repo.load_state(pid).model_copy(deep=True)
            do_prices = bool(refresh_prices and self.price_provider)
            do_fundamentals = bool(fetch_fundamentals and self.price_provider)
            if do_prices and self.price_provider:
                self.price_provider.refresh_portfolio_prices(snapshot)
            if do_fundamentals and self.price_provider:
                self.price_provider.fetch_fundamentals(snapshot, force=False)
            with self.repo.unit_of_work(pid) as uow:
                state = uow.load_state()
                _merge_refreshed_market_fields(
                    state,
                    snapshot,
                    merge_prices=do_prices,
                    merge_fundamentals=do_fundamentals,
                )
                recalc_all(state)
                uow.commit(state, LedgerChange(kind="unchanged"))
            return self._with_live_realized_ytd(state, pid)
        return self._with_live_realized_ytd(self.repo.load_state(pid), pid)

    def get_portfolio_state(self, refresh_prices: bool = True, portfolio_id: str = "default") -> str:
        from filelock import Timeout
        pid = validate_portfolio_id(portfolio_id)
        refresh_info: Dict[str, str] = {}
        try:
            if refresh_prices and self.price_provider:
                snapshot = self.repo.load_state(pid).model_copy(deep=True)
                refresh_info = self.price_provider.refresh_portfolio_prices(snapshot)
                with self.repo.unit_of_work(pid) as uow:
                    state = uow.load_state()
                    _merge_refreshed_market_fields(
                        state,
                        snapshot,
                        merge_prices=True,
                        merge_fundamentals=False,
                    )
                    recalc_all(state)
                    uow.commit(state, LedgerChange(kind="unchanged"))
            else:
                with self.repo.unit_of_work(pid) as uow:
                    state = uow.load_state()
                    recalc_all(state)
        except Timeout:
            return json.dumps({"error": f"portfolio lock timeout for '{portfolio_id}'"}, ensure_ascii=False)

        self._with_live_realized_ytd(state, pid)
        dump = state.model_dump(mode="json", exclude_none=True)
        if refresh_info or getattr(state, "price_refresh_info", None):
            dump["_price_refresh"] = refresh_info or getattr(state, "price_refresh_info", {})
        return json.dumps(dump, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Bucket Allocation
    # ------------------------------------------------------------------

    def get_structured_bucket_allocation(
        self, state: Optional[PortfolioState] = None, portfolio_id: str = "default"
    ) -> Tuple[List[Dict], Optional[str]]:
        pid = validate_portfolio_id(portfolio_id)
        st = state or self.repo.load_state(pid)
        return compute_target_allocation_variance(st)

    def simulate_bucket_shares(self, shares_pct: Dict[str, Decimal], portfolio_id: str = "default") -> Dict:
        return simulate_bucket_shares(self.repo.load_state(validate_portfolio_id(portfolio_id)), shares_pct)

    def structured_assign_holding_bucket(
        self, symbol: str, bucket_id: Optional[str], portfolio_id: str = "default"
    ) -> PortfolioState:
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            if bucket_id is not None:
                valid_bucket_ids = {t.bucket_id for t in state.allocation_targets}
                if bucket_id not in valid_bucket_ids:
                    raise ValueError(f"ไม่พบ bucket_id '{bucket_id}' ใน allocation targets")
            clean_sym = symbol.strip().upper()
            h = _find_holding(state, clean_sym)
            if not h:
                raise ValueError(f"ไม่พบสินทรัพย์ '{clean_sym}' ในพอร์ต")
            h.bucket_id = bucket_id
            uow.commit(state, LedgerChange(kind="unchanged"))
            return state

    def structured_batch_assign_holding_buckets(
        self, symbols: List[str], bucket_id: Optional[str], portfolio_id: str = "default"
    ) -> PortfolioState:
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            if bucket_id is not None:
                valid_bucket_ids = {t.bucket_id for t in state.allocation_targets}
                if bucket_id not in valid_bucket_ids:
                    raise ValueError(f"ไม่พบ bucket_id '{bucket_id}' ใน allocation targets")
            sym_set = {s.strip().upper() for s in symbols}
            found = 0
            for h in state.holdings:
                if h.symbol in sym_set:
                    h.bucket_id = bucket_id
                    found += 1
            if found == 0 and symbols:
                raise ValueError("ไม่พบสินทรัพย์ตามที่ระบุในพอร์ต")
            uow.commit(state, LedgerChange(kind="unchanged"))
            return state

    def structured_batch_reassign_holding_buckets(
        self, assignments: Dict[str, Optional[str]], portfolio_id: str = "default"
    ) -> PortfolioState:
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            valid_bucket_ids = {t.bucket_id for t in state.allocation_targets}
            clean_assignments = {s.strip().upper(): b for s, b in assignments.items()}
            for sym, b_id in clean_assignments.items():
                if b_id is not None and b_id not in valid_bucket_ids:
                    raise ValueError(f"ไม่พบ bucket_id '{b_id}' ใน allocation targets")
            found = 0
            for h in state.holdings:
                if h.symbol in clean_assignments:
                    h.bucket_id = clean_assignments[h.symbol]
                    found += 1
            if found == 0 and assignments:
                raise ValueError("ไม่พบสินทรัพย์ตามที่ระบุในพอร์ต")
            uow.commit(state, LedgerChange(kind="unchanged"))
            return state

    def structured_batch_remove_holdings(
        self, symbols: List[str], portfolio_id: str = "default"
    ) -> PortfolioState:
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            sym_set = {s.strip().upper() for s in symbols}
            if any(h.asset_type == "PVD" and h.symbol.upper() in sym_set for h in state.holdings):
                raise ValueError("PVD holding ลบจากรายการทั่วไปไม่ได้; ใช้การ reset พอร์ตเต็มรูปแบบ")
            before_len = len(state.holdings)
            state.holdings = [h for h in state.holdings if h.symbol not in sym_set]
            if len(state.holdings) == before_len and symbols:
                raise ValueError("ไม่พบสินทรัพย์ตามที่ระบุเพื่อลบ")
            recalc_all(state)
            uow.commit(state, LedgerChange(kind="unchanged"))
            return state

    def structured_reset_clean_slate(self, portfolio_id: str = "default") -> PortfolioState:
        pid = validate_portfolio_id(portfolio_id)
        return self.repo.backup_and_reset_clean_slate(portfolio_id=pid)

    def structured_upsert_allocation_targets(
        self, targets: List[AllocationTarget], portfolio_id: str = "default"
    ) -> PortfolioState:
        pid = validate_portfolio_id(portfolio_id)
        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            # Decimal sum: a float sum of e.g. 1 + 0.01 + 99 drifts to 100.01000000000001
            # and would reject input the UI and the advisory guardrail both accept (C5).
            total_pct = sum((to_decimal(t.target_percent) for t in targets), Decimal("0"))
            if abs(total_pct - Decimal("100")) > to_decimal(ALLOCATION_SUM_TOLERANCE_PCT):
                raise ValueError(f"ผลรวม target_percent ({total_pct:.2f}%) ต้องเท่ากับ 100%")
            _check_bucket_names(targets)
            state.allocation_targets = list(targets)
            kept = {t.bucket_id for t in targets}
            for h in state.holdings:
                if h.bucket_id not in kept:
                    h.bucket_id = None
            if state.allocation_plan_origin:
                origin = dict(state.allocation_plan_origin)
                origin["is_modified_since_apply"] = True
                state.allocation_plan_origin = origin
            uow.commit(state, LedgerChange(kind="unchanged"))
            return state

    def compute_allocation_breakdown(
        self, group_by: Literal["asset_type", "currency"] = "asset_type", portfolio_id: str = "default"
    ) -> str:
        from filelock import Timeout
        from tools.tool_errors import LOCK_TIMEOUT
        pid = validate_portfolio_id(portfolio_id)
        try:
            state = self.repo.load_state(pid)
            breakdown = compute_allocation_breakdown(state, group_by=group_by)
            total_nav = float(state.summary.total_value_thb)
            return json.dumps(
                {
                    "group_by": group_by,
                    "total_nav_thb": total_nav,
                    "breakdown": breakdown,
                    "generated_at": _now_iso(),
                },
                ensure_ascii=False,
                indent=2,
            )
        except Timeout:
            return LOCK_TIMEOUT.format(detail=f"portfolio lock '{pid}'")
