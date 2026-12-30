"""Gold and funds are watched by price only, and replaced theses take their alerts with them."""
import sqlite3
from contextlib import closing
from decimal import Decimal
from types import SimpleNamespace

import pytest

from api.db.adapters import SqliteThesisExceptionRepositoryAdapter
from application.thesis.thesis_service import ThesisApplicationService
from application.thesis.thesis_synthesis_service import ThesisSynthesisApplicationService
from core.portfolio_advisory.guardrails import native_prices_by_symbol
from core.thesis.models import FalsifierRule
from tools.thesis.market_observation_adapter import VaultMarketObservationAdapter
from tools.thesis.thesis_file_store import ThesisFileStore
from tests.analyses import views

GOLD = SimpleNamespace(symbol="GOLD-99.99", asset_type="Gold", current_price_thb=124521.81, current_price_usd=3667.8)
FUND = SimpleNamespace(symbol="SCBS&P500E", asset_type="Fund", current_price_thb=42.0556, current_price_usd=1.2388)
STOCK = SimpleNamespace(symbol="V", asset_type="Stock", market="US", current_price_usd=440.76, current_price_thb=14963.8)
COMPANY_RULES = [
    FalsifierRule("F-REV", "revenue_growth_yoy", "<", Decimal("8.4")),
    FalsifierRule("F-PRICE", "current_price", "<", Decimal("100")),
]


@pytest.fixture
def exceptions(tmp_path):
    return SqliteThesisExceptionRepositoryAdapter(db_path=str(tmp_path / "state.sqlite"))


@pytest.fixture
def service(tmp_path, exceptions):
    observer = VaultMarketObservationAdapter(
        SimpleNamespace(get_all_equity_sidecars=dict),
        holding_prices=lambda: native_prices_by_symbol([GOLD, FUND, STOCK]),
    )
    return ThesisApplicationService(
        ThesisFileStore(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault"), exceptions, observer
    )


def _synth(service, holdings=(GOLD, FUND, STOCK), sidecar=None):
    return ThesisSynthesisApplicationService(
        service,
        sidecar_reader=lambda ticker: views({ticker: sidecar})[ticker] if sidecar else None,
        portfolio_reader=lambda **_: SimpleNamespace(holdings=list(holdings)),
    )


@pytest.mark.parametrize("ticker, stop, unit", [("GOLD-99.99", "105843.54", "THB"), ("SCBS&P500E", "35.75", "THB")])
def test_gold_and_funds_get_a_price_rule_only(service, ticker, stop, unit):
    result = _synth(service).synthesize_thesis_for_ticker(ticker)

    assert [(f["metric_name"], f["unit"]) for f in result["falsifiers"]] == [("current_price", unit)]
    assert Decimal(result["falsifiers"][0]["threshold_value"]) == Decimal(stop)
    assert result["catalysts"] == []
    assert result["evidence_tier"] == "INFERRED"
    assert "price only" in result["claim"]["claim_statement"]
    assert service.run_watchdog_scan(ticker=ticker) == []


@pytest.mark.parametrize("floors", [{"custom_growth_floor": 8.4}, {"custom_margin_floor": 14.0}])
def test_company_floors_are_refused_for_gold(service, floors):
    with pytest.raises(ValueError, match="not a company"):
        _synth(service).synthesize_thesis_for_ticker("GOLD-99.99", **floors)
    assert service.get_active_thesis("GOLD-99.99") is None


def test_unknown_ticker_is_refused_instead_of_guessed_to_be_a_stock(service):
    with pytest.raises(ValueError, match="no readable holding"):
        _synth(service).synthesize_thesis_for_ticker("LHGRID")


def test_unreadable_portfolio_is_refused_instead_of_guessed_to_be_a_stock(service):
    def broken(**_):
        raise OSError("portfolio locked")

    synth = ThesisSynthesisApplicationService(service, sidecar_reader=lambda _t: None, portfolio_reader=broken)
    with pytest.raises(ValueError, match="no readable holding"):
        synth.synthesize_thesis_for_ticker("SCBS&P500E")


def test_unheld_stock_is_accepted_when_the_caller_names_its_company_floors(service):
    result = _synth(service).synthesize_thesis_for_ticker(
        "GOOGL", dry_run=True, custom_stop_loss=140.0, custom_growth_floor=10.0, custom_margin_floor=25.0)
    assert [f["metric_name"] for f in result["falsifiers"]] == ["current_price", "revenue_growth_yoy", "operating_margin"]


def test_stock_keeps_its_company_rules(service):
    sidecar = {"quant_signals": {"company_name": "Visa Inc.", "revenue_growth_yoy_pct": 13.24, "fcf_margin_pct": 37.68,
                                 "raw_analysis_price": 428.21}}
    for holdings in ([STOCK], []):  # held, and only analysed
        result = _synth(service, holdings, sidecar).synthesize_thesis_for_ticker("V", dry_run=True)
        assert [(f["metric_name"], f["threshold_value"]) for f in result["falsifiers"]] == [
            ("current_price", "363.98"), ("revenue_growth_yoy", "9.3"), ("fcf_margin", "26.4")]
        assert result["catalysts"][0]["event_name"] == "V Periodic Financial Disclosure"


@pytest.mark.parametrize("bear, summary, stop", [
    (42.37, "", "85.00"),    # so low that it would never warn
    (69.99, "", "85.00"),
    (70, "", "70"),
    (92.5, "", "92.5"),
    (100, "", "85.00"),      # already broken on the day it is set
    (346.76, "", "85.00"),
    (None, "", "85.00"),
    (90, "ตัดขาดทุนที่ 80.00", "80.00"),
    (90, "ตัดขาดทุนที่ 42.37", "90"),
    (42.37, "ตัดขาดทุนที่ 120.00", "85.00"),
])
def test_price_floor_must_be_near_enough_to_warn(service, bear, summary, stop):
    sidecar = {"base_case_summary": summary, "quant_signals": {
        "raw_analysis_price": 100, "dcf_result": {"scenarios": {"bear": {"target_price": bear}}}}}
    result = _synth(service, sidecar=sidecar).synthesize_thesis_for_ticker("V", dry_run=True)
    assert Decimal(result["falsifiers"][0]["threshold_value"]) == Decimal(stop)


def test_price_floor_the_user_gives_is_kept_and_none_is_guessed_without_a_price(service):
    sidecar = {"quant_signals": {"raw_analysis_price": 100, "dcf_result": {"scenarios": {"bear": {"target_price": 90}}}}}
    synth = _synth(service, holdings=(), sidecar=sidecar)
    assert synth.synthesize_thesis_for_ticker("V", dry_run=True, custom_stop_loss=40)["stop_loss"] == 40
    sidecar["quant_signals"]["raw_analysis_price"] = 0
    result = synth.synthesize_thesis_for_ticker("V", dry_run=True)
    assert "current_price" not in [f["metric_name"] for f in result["falsifiers"]]


def _pending(exceptions, ticker="GOLD-99.99"):
    return [(e.claim_id, e.metric_name) for e in exceptions.list_pending_exceptions(ticker)]


def test_revising_closes_old_alerts_and_a_rescan_does_not_reopen_them(service, exceptions):
    service.record_new_thesis("GOLD-99.99", "old", COMPANY_RULES)
    service.record_new_thesis("V", "stock", COMPANY_RULES)
    service.run_watchdog_scan(as_of_date_str="2026-12-22")
    assert _pending(exceptions) == [("TH-GOLD-99.99-v1", "revenue_growth_yoy")]

    old_alert = exceptions.list_pending_exceptions("GOLD-99.99")[0]
    service.revise_thesis("GOLD-99.99", "price only", COMPANY_RULES[1:])
    exceptions.insert_exception(old_alert)
    service.run_watchdog_scan(as_of_date_str="2026-12-22")

    assert _pending(exceptions) == []
    assert _pending(exceptions, "V") == [("TH-V-v1", "revenue_growth_yoy")]


def test_retired_thesis_stays_retired_until_a_new_one_is_written(service, exceptions, tmp_path):
    service.record_new_thesis("LHGRID", "old", COMPANY_RULES)
    service.run_watchdog_scan(as_of_date_str="2026-12-22")
    assert len(_pending(exceptions, "LHGRID")) == 2  # not held, so not even the price is known

    assert service.retire_thesis("LHGRID", author_role="HERMES_ADVISOR").claim_id == "TH-LHGRID-v2"
    assert service.get_active_thesis("LHGRID") is None
    assert service.list_active_theses() == []
    assert service.run_watchdog_scan(as_of_date_str="2026-12-23") == []
    assert _pending(exceptions, "LHGRID") == []
    assert service.retire_thesis("LHGRID") is None
    assert "RETIRED" in next((tmp_path / "vault").rglob("LHGRID.md")).read_text(encoding="utf-8")

    again = service.record_new_thesis("LHGRID", "bought again", COMPANY_RULES[1:])
    assert (again.version, again.prior_claim_id) == (3, "TH-LHGRID-v2")
    assert service.get_active_thesis("LHGRID").claim_id == "TH-LHGRID-v3"


def test_closed_rows_are_kept_as_revised(service, exceptions, tmp_path):
    service.record_new_thesis("GOLD-99.99", "old", COMPANY_RULES)
    service.run_watchdog_scan(as_of_date_str="2026-12-22")
    service.revise_thesis("GOLD-99.99", "price only")
    with closing(sqlite3.connect(tmp_path / "state.sqlite")) as conn:
        assert conn.execute("SELECT status, COUNT(*) FROM thesis_exceptions GROUP BY 1").fetchall() == [("REVISED", 1)]


def test_holding_prices_use_the_native_currency_and_are_read_once():
    reads = []
    observer = VaultMarketObservationAdapter(
        SimpleNamespace(get_all_equity_sidecars=dict),
        holding_prices=lambda: reads.append(1) or native_prices_by_symbol([GOLD, FUND, STOCK]),
    ).snapshot()
    assert observer.get_financial_metric("GOLD-99.99", "current_price") == Decimal("124521.81")
    assert observer.get_financial_metric("SCBS&P500E", "current_price") == Decimal("42.0556")
    assert observer.get_financial_metric("V", "current_price") == Decimal("440.76")
    assert observer.get_financial_metric("GOLD-99.99", "revenue_growth_yoy") is None
    assert observer.get_financial_metric("LHGRID", "current_price") is None
    assert len(reads) == 1


def _scan(service, day, **metrics):
    return service.run_watchdog_scan(
        "V", as_of_date_str=day, observed_metrics_override={k: Decimal(v) for k, v in metrics.items()})


def _statuses(tmp_path):
    with closing(sqlite3.connect(tmp_path / "state.sqlite")) as conn:
        return conn.execute(
            "SELECT exception_type, metric_name, status FROM thesis_exceptions ORDER BY detected_at_utc, metric_name"
        ).fetchall()


def test_alerts_close_when_the_rule_is_checked_again_and_passes(service, exceptions, tmp_path):
    service.record_new_thesis("V", "stock", COMPANY_RULES)
    _scan(service, "2026-12-20", current_price="90")  # price broken, growth without data
    assert len(_pending(exceptions, "V")) == 2

    _scan(service, "2026-12-21", current_price="110", revenue_growth_yoy="13")
    assert _pending(exceptions, "V") == []
    assert _statuses(tmp_path) == [
        ("FALSIFIER_BREACHED", "current_price", "RESOLVED"), ("NOT_EVALUABLE", "revenue_growth_yoy", "RESOLVED")]


def test_a_broken_rule_stays_open_while_broken_or_unchecked(service, exceptions):
    service.record_new_thesis("V", "stock", COMPANY_RULES[:1])
    _scan(service, "2026-12-20", revenue_growth_yoy="5")
    _scan(service, "2026-12-21", revenue_growth_yoy="4")
    assert len(_pending(exceptions, "V")) == 2
    _scan(service, "2026-12-22")  # no data: neither confirms nor clears the breach
    assert [e.exception_type for e in exceptions.list_pending_exceptions("V")].count("FALSIFIER_BREACHED") == 2


def test_a_backdated_scan_does_not_close_newer_alerts(service, exceptions):
    service.record_new_thesis("V", "stock", COMPANY_RULES[:1])
    _scan(service, "2026-12-20", revenue_growth_yoy="5")
    _scan(service, "2026-12-01", revenue_growth_yoy="13")
    assert len(_pending(exceptions, "V")) == 1


def test_the_same_alert_reopens_when_it_returns_on_the_same_day(service, exceptions):
    service.record_new_thesis("V", "stock", COMPANY_RULES[:1])
    for growth, open_alerts in (("5", 1), ("13", 0), ("5", 1)):
        _scan(service, "2026-12-20", revenue_growth_yoy=growth)
        assert len(_pending(exceptions, "V")) == open_alerts


def test_an_old_analysis_price_does_not_hide_a_broken_stop_on_a_held_stock(tmp_path, exceptions):
    analysed = {t: {"quant_signals": {"raw_analysis_price": 347.28}} for t in ("UNH", "PG")}
    held = SimpleNamespace(symbol="UNH", asset_type="Stock", market="US", current_price_usd=335.0)
    observer = VaultMarketObservationAdapter(
        SimpleNamespace(get_all_equity_sidecars=lambda: views(analysed)), lambda: native_prices_by_symbol([held]))
    service = ThesisApplicationService(
        ThesisFileStore(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault"), exceptions, observer)
    service.record_new_thesis("UNH", "stop", [FalsifierRule("F", "current_price", "<", Decimal("339.47"))])

    for day in ("2026-12-24", "2026-12-25"):
        service.run_watchdog_scan(as_of_date_str=day)
    assert len(_pending(exceptions, "UNH")) == 2
    assert observer.get_financial_metric("PG", "current_price") == Decimal("347.28")  # not held
