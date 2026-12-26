"""Changing the buckets never loses money from the table, and a bucket goal follows a real bucket."""
from decimal import Decimal

import pytest

import tests.unit.portfolio.test_dates_buckets_and_cash_history as base
from tools.portfolio.domain.calculations import compute_target_allocation_variance
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.models import AllocationTarget, GoalsState
from tools.portfolio.services.goal_service import PortfolioGoalService
from tools.portfolio.services.portfolio_state_service import PortfolioStateService

repo = base.repo


def _target(bucket_id, percent, name=None):
    return AllocationTarget(bucket_id=bucket_id, name=name or bucket_id.title(), target_percent=percent)


def _buckets(repo):
    return {h.symbol: h.bucket_id for h in repo.load_state("default").holdings}


@pytest.fixture
def filled(repo):
    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.allocation_targets = [_target("core", 60), _target("cash", 40)]
        for h in state.holdings:
            h.bucket_id = "core" if h.symbol == "AAPL" else "cash"
            h.current_price_usd = 100.0 if h.symbol == "AAPL" else h.current_price_usd
        uow.commit(state, LedgerChange(kind="unchanged"))
    return repo


@pytest.mark.parametrize("gone", ["core", "cash"])
def test_a_removed_bucket_leaves_its_money_in_the_table(filled, gone):
    kept = "cash" if gone == "core" else "core"
    PortfolioStateService(repo=filled).structured_upsert_allocation_targets([_target(kept, 100)], "default")

    state = filled.load_state("default")
    summaries, _ = compute_target_allocation_variance(state)
    rows = {s["bucket_id"]: Decimal(str(s["actual_value_thb"])) for s in summaries}
    assert set(rows) == {kept, "unassigned"}
    assert rows["unassigned"] > 0
    assert sum(rows.values()) == Decimal(str(state.summary.total_value_thb))


def test_a_new_name_keeps_the_holdings_in_place(filled):
    before = _buckets(filled)
    PortfolioStateService(repo=filled).structured_upsert_allocation_targets(
        [_target("core", 70, "หุ้นหลัก"), _target("cash", 30)], "default"
    )
    assert _buckets(filled) == before


@pytest.mark.parametrize(
    ("targets", "message"),
    [
        ([_target("core", 50), _target("core", 50, "Other")], "ซ้ำ"),
        ([_target("core", 50), _target(" core ", 50, "Other")], "ซ้ำ"),
        ([_target("core", 100, "  ")], "ชื่อ"),
        ([_target(" ", 100, "Core")], "ใช้ไม่ได้"),
        ([_target("Unassigned", 100, "Core")], "ใช้ไม่ได้"),
    ],
)
def test_unusable_buckets_are_refused_and_nothing_changes(filled, targets, message):
    before = _buckets(filled)
    with pytest.raises(ValueError, match=message):
        PortfolioStateService(repo=filled).structured_upsert_allocation_targets(targets, "default")
    assert _buckets(filled) == before
    assert [t.bucket_id for t in filled.load_state("default").allocation_targets] == ["core", "cash"]


class _Goals:
    def __init__(self):
        self.state = GoalsState(last_updated="2026-12-26")

    def load_goals(self, portfolio_id=None):
        return self.state

    def save_goals(self, state):
        self.state = state


@pytest.mark.parametrize("bucket_id", [None, "", "growth"])
def test_a_bucket_goal_needs_a_bucket_of_the_portfolio(filled, bucket_id):
    goals = _Goals()
    with pytest.raises(ValueError, match="Bucket"):
        PortfolioGoalService(goals, filled).structured_upsert_goal(
            "โต", "bucket_target", 1000.0, portfolio_id="default", bucket_id=bucket_id
        )
    assert goals.state.goals == []


def test_a_bucket_goal_is_saved_and_other_goals_need_no_bucket(filled):
    goals = _Goals()
    service = PortfolioGoalService(goals, filled)
    service.get_structured_goals = lambda portfolio_id=None: []
    service.structured_upsert_goal("โต", "bucket_target", 1000.0, portfolio_id="default", bucket_id="core")
    service.structured_upsert_goal("รวม", "nav_target", 1000.0, portfolio_id="default")
    assert [(g.name, g.bucket_id) for g in goals.state.goals] == [("โต", "core"), ("รวม", None)]
