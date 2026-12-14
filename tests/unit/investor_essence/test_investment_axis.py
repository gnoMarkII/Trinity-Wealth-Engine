"""Unit tests for InvestmentAxis pure domain validation and confirmation."""
from decimal import Decimal
import pytest

from core.investor_essence.models import (
    AllocationBasis,
    AllocationPlanRow,
    ArtifactRef,
    InvestmentAxisDraft,
    NumericPolicyField,
    NumericPolicyOrigin,
)
from core.investor_essence.investment_axis import (
    build_confirmed_axis,
    ensure_gold_allocation_row,
    validate_axis_completeness,
)


def _make_valid_draft() -> InvestmentAxisDraft:
    risk_limits = {
        "mdd_max_annual": NumericPolicyField(
            field_id="mdd_max_annual",
            value=Decimal("15.00"),
            unit="percent",
            calculation_basis="annual_nav_drawdown",
            origin=NumericPolicyOrigin.USER_INPUT,
            is_confirmed=True,
        ),
        "max_loss_per_trade": NumericPolicyField(
            field_id="max_loss_per_trade",
            value=Decimal("2.00"),
            unit="percent",
            calculation_basis="portfolio_nav_at_entry",
            origin=NumericPolicyOrigin.USER_INPUT,
            is_confirmed=True,
        ),
    }

    return InvestmentAxisDraft(
        draft_id="axis_draft_1",
        portfolio_id="port_main",
        essence_ref=ArtifactRef(
            document_key="investor-essence/current",
            note_id="note_ess_1",
            revision_id="rev_1",
            content_hash="abc",
            artifact_set_hash="set_hash_1",
        ),
        context_ref="fc_snap_1",
        basic_policy="ลงทุนเพื่อสร้างกระแสเงินสดและเติบโตอย่างยั่งยืน",
        risk_limits=risk_limits,
        invest_targets=["หุ้นปันผลคุณภาพสูง", "กองทุนรวมตราสารหนี้"],
        exclude_targets=["หุ้นปั่นที่ไม่มีกำไร", "คริปโตเคอร์เรนซีเก็งกำไร"],
        primary_methods=["คัดเลือกหุ้นคุณค่าที่มี Dividend Yield > 4%"],
        secondary_methods=["DCA รายเดือนเพื่อเฉลี่ยต้นทุน"],
        investment_horizon="ระยะยาวมากกว่า 7 ปี",
        rebalance_frequency="ทุก 6 เดือน หรือเมื่อสัดส่วนเบี่ยงเบนเกิน 5%",
        allocation_basis=AllocationBasis.ASSET_CLASS,
        allocation_rows=[
            AllocationPlanRow(
                allocation_id="cat_stock",
                category_name="หุ้นปันผล",
                target_percent=Decimal("70.00"),
                role_description="สร้างกระแสเงินสด",
            ),
            AllocationPlanRow(
                allocation_id="cat_bond",
                category_name="ตราสารหนี้",
                target_percent=Decimal("30.00"),
                role_description="ลดความผันผวน",
            ),
        ],
        role_models=["Warren Buffett (หลักการลงทุนในธุรกิจที่เข้าใจและมีคูเมือง)"],
        non_actions=[
            "จะไม่ใช้ Leverage หรือกู้ยืมเงินมาลงทุนเด็ดขาด",
            "จะไม่ซื้อหุ้นตามกระแสโซเชียลมีเดียโดยไม่ศึกษาข้อมูล",
            "จะไม่ขายหุ้นเพราะความตื่นตระหนกของตลาดระยะสั้น",
        ],
        numeric_fields=risk_limits,
    )


class TestInvestmentAxisValidation:
    def test_valid_draft_has_no_errors(self):
        draft = _make_valid_draft()
        errors = validate_axis_completeness(draft)
        assert len(errors) == 0

    def test_missing_basic_policy_fails(self):
        draft = _make_valid_draft()
        draft = InvestmentAxisDraft(
            draft_id=draft.draft_id,
            portfolio_id=draft.portfolio_id,
            essence_ref=draft.essence_ref,
            context_ref=draft.context_ref,
            basic_policy="",
            risk_limits=draft.risk_limits,
            invest_targets=draft.invest_targets,
            exclude_targets=draft.exclude_targets,
            primary_methods=draft.primary_methods,
            secondary_methods=draft.secondary_methods,
            investment_horizon=draft.investment_horizon,
            allocation_basis=draft.allocation_basis,
            allocation_rows=draft.allocation_rows,
            rebalance_frequency=draft.rebalance_frequency,
            role_models=draft.role_models,
            non_actions=draft.non_actions,
            numeric_fields=draft.numeric_fields,
        )
        errors = validate_axis_completeness(draft)
        assert any("Section 1" in e for e in errors)

    def test_unconfirmed_risk_limits_fail(self):
        draft = _make_valid_draft()
        unconfirmed_mdd = NumericPolicyField(
            field_id="mdd_max_annual",
            value=Decimal("15.00"),
            unit="percent",
            calculation_basis="annual_nav_drawdown",
            origin=NumericPolicyOrigin.AI_PROPOSAL,
            is_confirmed=False,
        )
        updated_limits = dict(draft.risk_limits)
        updated_limits["mdd_max_annual"] = unconfirmed_mdd
        draft = InvestmentAxisDraft(
            draft_id=draft.draft_id,
            portfolio_id=draft.portfolio_id,
            essence_ref=draft.essence_ref,
            context_ref=draft.context_ref,
            basic_policy=draft.basic_policy,
            risk_limits=updated_limits,
            invest_targets=draft.invest_targets,
            exclude_targets=draft.exclude_targets,
            primary_methods=draft.primary_methods,
            secondary_methods=draft.secondary_methods,
            investment_horizon=draft.investment_horizon,
            allocation_basis=draft.allocation_basis,
            allocation_rows=draft.allocation_rows,
            rebalance_frequency=draft.rebalance_frequency,
            role_models=draft.role_models,
            non_actions=draft.non_actions,
            numeric_fields=draft.numeric_fields,
        )
        errors = validate_axis_completeness(draft)
        assert any("MDD สูงสุดต่อปี" in e for e in errors)

    def test_allocation_sum_not_100_fails(self):
        draft = _make_valid_draft()
        bad_rows = [
            AllocationPlanRow(
                allocation_id="cat_stock",
                category_name="หุ้น",
                target_percent=Decimal("50.00"),
                role_description="หุ้น",
            ),
            AllocationPlanRow(
                allocation_id="cat_bond",
                category_name="ตราสารหนี้",
                target_percent=Decimal("30.00"),
                role_description="ตราสารหนี้",
            ),
        ]
        draft = InvestmentAxisDraft(
            draft_id=draft.draft_id,
            portfolio_id=draft.portfolio_id,
            essence_ref=draft.essence_ref,
            context_ref=draft.context_ref,
            basic_policy=draft.basic_policy,
            risk_limits=draft.risk_limits,
            invest_targets=draft.invest_targets,
            exclude_targets=draft.exclude_targets,
            primary_methods=draft.primary_methods,
            secondary_methods=draft.secondary_methods,
            investment_horizon=draft.investment_horizon,
            allocation_basis=draft.allocation_basis,
            allocation_rows=bad_rows,
            rebalance_frequency=draft.rebalance_frequency,
            role_models=draft.role_models,
            non_actions=draft.non_actions,
            numeric_fields=draft.numeric_fields,
        )
        errors = validate_axis_completeness(draft)
        assert any("สัดส่วนรวมต้องเท่ากับ 100%" in e for e in errors)

    def test_fewer_than_3_non_actions_fails(self):
        draft = _make_valid_draft()
        draft = InvestmentAxisDraft(
            draft_id=draft.draft_id,
            portfolio_id=draft.portfolio_id,
            essence_ref=draft.essence_ref,
            context_ref=draft.context_ref,
            basic_policy=draft.basic_policy,
            risk_limits=draft.risk_limits,
            invest_targets=draft.invest_targets,
            exclude_targets=draft.exclude_targets,
            primary_methods=draft.primary_methods,
            secondary_methods=draft.secondary_methods,
            investment_horizon=draft.investment_horizon,
            allocation_basis=draft.allocation_basis,
            allocation_rows=draft.allocation_rows,
            rebalance_frequency=draft.rebalance_frequency,
            role_models=draft.role_models,
            non_actions=[
                "ไม่กู้เงินมาลงทุน",
                "ไม่ซื้อหุ้นปั่น",
            ],
            numeric_fields=draft.numeric_fields,
        )
        errors = validate_axis_completeness(draft)
        assert any("Section 8 (สิ่งที่จะไม่ทำ)" in e for e in errors)

    def test_duplicate_non_actions_fails(self):
        draft = _make_valid_draft()
        draft = InvestmentAxisDraft(
            draft_id=draft.draft_id,
            portfolio_id=draft.portfolio_id,
            essence_ref=draft.essence_ref,
            context_ref=draft.context_ref,
            basic_policy=draft.basic_policy,
            risk_limits=draft.risk_limits,
            invest_targets=draft.invest_targets,
            exclude_targets=draft.exclude_targets,
            primary_methods=draft.primary_methods,
            secondary_methods=draft.secondary_methods,
            investment_horizon=draft.investment_horizon,
            allocation_basis=draft.allocation_basis,
            allocation_rows=draft.allocation_rows,
            rebalance_frequency=draft.rebalance_frequency,
            role_models=draft.role_models,
            non_actions=[
                "ไม่กู้เงินมาลงทุน",
                "ไม่ซื้อหุ้นปั่น",
                "ไม่กู้เงินมาลงทุน",  # duplicate
            ],
            numeric_fields=draft.numeric_fields,
        )
        errors = validate_axis_completeness(draft)
        assert any("อย่างน้อย 3 ข้อที่ไม่ซ้ำกัน" in e for e in errors)

    def test_build_confirmed_axis_success(self):
        draft = _make_valid_draft()
        confirmed = build_confirmed_axis(
            confirmation_id="axis_conf_1",
            draft=draft,
            confirmed_at_iso="2026-10-08T11:00:00Z",
        )
        assert confirmed.confirmation_id == "axis_conf_1"
        assert confirmed.portfolio_id == "port_main"
        assert confirmed.complete_sections["basic_policy"] == draft.basic_policy
        assert len(confirmed.non_actions) == 3
        assert confirmed.content_hash is not None
        assert len(confirmed.content_hash) == 64

    def test_build_confirmed_axis_incomplete_fails(self):
        draft = _make_valid_draft()
        draft = InvestmentAxisDraft(
            draft_id=draft.draft_id,
            portfolio_id=draft.portfolio_id,
            essence_ref=draft.essence_ref,
            context_ref=draft.context_ref,
            basic_policy="",
            risk_limits=draft.risk_limits,
            invest_targets=draft.invest_targets,
            exclude_targets=draft.exclude_targets,
            primary_methods=draft.primary_methods,
            secondary_methods=draft.secondary_methods,
            investment_horizon=draft.investment_horizon,
            allocation_basis=draft.allocation_basis,
            allocation_rows=draft.allocation_rows,
            rebalance_frequency=draft.rebalance_frequency,
            role_models=draft.role_models,
            non_actions=draft.non_actions,
            numeric_fields=draft.numeric_fields,
        )
        with pytest.raises(ValueError, match="Cannot confirm investment axis with incomplete sections"):
            build_confirmed_axis(
                confirmation_id="axis_conf_1",
                draft=draft,
                confirmed_at_iso="2026-10-08T11:00:00Z",
            )


def test_create_axis_draft_passes_portfolio_goals():
    from application.investor_essence.investment_axis_service import InvestmentAxisService
    from application.investor_essence.testing.fakes import (
        FakeAxisGenerator,
        FakeClock,
        FakeIdGenerator,
        FakePortfolioPlanningAdapter,
        FakeInvestorRuntimeUowFactory,
    )

    uow_factory = FakeInvestorRuntimeUowFactory()
    with uow_factory.open() as uow:
        uow.planning.set_confirmed_pointer("workspace", "investor_essence", "ref:v1:note1:hash1", None)
        uow.commit()

    goals_data = [
        {
            "name": "พอร์ต 10 ล้านบาท",
            "goal_type": "nav_target",
            "target_amount_thb": 10000000.0,
            "deadline": "2036-12-31",
            "notes": "อิสรภาพทางการเงิน",
        }
    ]
    planning_adapter = FakePortfolioPlanningAdapter(goals=goals_data)
    axis_gen = FakeAxisGenerator()

    service = InvestmentAxisService(
        uow_factory=uow_factory,
        axis_generator=axis_gen,
        clock=FakeClock(),
        id_gen=FakeIdGenerator(),
        portfolio_planning=planning_adapter,
    )

    view = service.create_axis_draft("port_main")
    assert view.portfolio_id == "port_main"
    assert len(axis_gen.call_history) == 1
    call = axis_gen.call_history[0]
    assert call["goals"] == goals_data
    gold_rows = [
        r for r in view.allocation_rows
        if "ทอง" in r.get("category_name", "") or "GOLD" in r.get("category_name", "").upper()
    ]
    assert len(gold_rows) == 1
    assert gold_rows[0]["allocation_id"] == "cat_gold"
    assert gold_rows[0]["target_percent"] == "0.00"


def test_ensure_gold_allocation_row_behavior_and_bucket_matrix_compatibility():
    base_rows = [
        AllocationPlanRow("cat_gold", "หุ้นโลก", Decimal("70.00"), "Growth"),
        AllocationPlanRow("cat_bond", "ตราสารหนี้", Decimal("30.00"), "Safety"),
    ]
    with_gold = ensure_gold_allocation_row(base_rows)
    assert len(with_gold) == 3
    assert with_gold[-1].allocation_id == "cat_gold_2"
    assert with_gold[-1].category_name == "ทองคำ (Gold)"
    assert with_gold[-1].target_percent == Decimal("0.00")
    assert sum((r.target_percent for r in with_gold), Decimal("0.00")) == Decimal("100.00")

    # Does not duplicate when Gold row is already present
    already_has_gold = [
        AllocationPlanRow("cat_1", "หุ้นโลก", Decimal("90.00"), "Growth"),
        AllocationPlanRow("cat_2", "Gold Bullion", Decimal("10.00"), "Inflation hedge"),
    ]
    assert ensure_gold_allocation_row(already_has_gold) == already_has_gold

    # Matrix reconciliation & bucket validation accept 0.00% Gold row cleanly
    from core.investor_essence.bucket_validation import reconcile_allocation_matrix, validate_bucket_plan_completeness
    from core.investor_essence.models import BucketPlanDraft, PurposeBucketDraft

    buckets = [
        PurposeBucketDraft(
            bucket_id="b_core",
            name="Core Portfolio",
            role="Global equities growth",
            color="#2563eb",
            target_percent=Decimal("70.00"),
            eligible_assets=["ETF"],
        ),
        PurposeBucketDraft(
            bucket_id="b_safety",
            name="Safety Buffer",
            role="Bond liquidity buffer",
            color="#10b981",
            target_percent=Decimal("30.00"),
            eligible_assets=["Bonds"],
        ),
    ]
    axis_row_dicts = [
        {
            "allocation_id": r.allocation_id,
            "category_name": r.category_name,
            "target_percent": str(r.target_percent),
            "role_description": r.role_description,
        }
        for r in with_gold
    ]
    cells = reconcile_allocation_matrix(axis_rows=axis_row_dicts, purpose_buckets=buckets)
    plan = BucketPlanDraft(
        draft_id="bp_1",
        portfolio_id="port_main",
        essence_ref=ArtifactRef("ess-doc", "es1", "1", "h0", "h0"),
        axis_ref=ArtifactRef("axis-doc", "ax1", "1", "h1", "h1"),
        context_ref="ctx_1",
        portfolio_checkpoint={},
        purpose_buckets=buckets,
        allocation_basis=AllocationBasis.ASSET_CLASS,
        mapping_weights=cells,
        constraints=[],
        remapping=[],
    )
    assert validate_bucket_plan_completeness(
        plan,
        axis_allocation_targets={r.allocation_id: r.target_percent for r in with_gold},
    ) == []


def test_create_axis_draft_with_default_gold_can_confirm_when_context_ready():
    from application.investor_essence.investment_axis_service import InvestmentAxisService
    from application.investor_essence.testing.fakes import (
        FakeAxisGenerator,
        FakeClock,
        FakeIdGenerator,
        FakeInvestorRuntimeUowFactory,
    )
    from core.investor_essence.financial_context import update_readiness
    from core.investor_essence.models import FinancialContextSnapshot

    uow_factory = FakeInvestorRuntimeUowFactory()
    with uow_factory.open() as uow:
        uow.planning.set_confirmed_pointer("workspace", "investor_essence", "ref:v1:note1:hash1", None)
        uow.planning.save_context_snapshot(
            update_readiness(
                FinancialContextSnapshot(
                    snapshot_id="ctx_ready",
                    portfolio_id="port_gold_zero",
                    horizon_years=Decimal("10"),
                    emergency_reserves_amount=Decimal("200000"),
                    unknown_fields=[],
                )
            )
        )
        uow.commit()

    service = InvestmentAxisService(
        uow_factory=uow_factory,
        axis_generator=FakeAxisGenerator(),
        clock=FakeClock(),
        id_gen=FakeIdGenerator(),
    )
    draft_view = service.create_axis_draft("port_gold_zero")
    receipt = service.confirm_axis(
        draft_id=draft_view.draft_id,
        expected_draft_revision=draft_view.revision,
    )
    assert receipt.status == "committed"
    confirmed = service.get_current_confirmed_axis("port_gold_zero")
    assert confirmed is not None
    assert any(r["category"] == "ทองคำ (Gold)" and r["target_percent"] == "0.00" for r in confirmed["allocation_rows"])

