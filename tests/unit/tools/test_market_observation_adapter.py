from decimal import Decimal

from tools.thesis.market_observation_adapter import VaultMarketObservationAdapter


class _Sidecars:
    def __init__(self, values):
        self.values = values

    def get_all_equity_sidecars(self):
        return self.values


def test_actual_quant_signals_zero_and_raw_price_are_mapped():
    adapter = VaultMarketObservationAdapter(_Sidecars({
        "ACME": {
            "quant_signals": {
                "revenue_growth_yoy_pct": 0,
                "fcf_margin_pct": 0,
                "raw_analysis_price_str": "0.00",
            }
        }
    }))
    assert adapter.get_financial_metric("ACME", "revenue_growth_yoy") == Decimal("0")
    assert adapter.get_financial_metric("ACME", "fcf_margin") == Decimal("0")
    assert adapter.get_financial_metric("ACME", "current_price") == Decimal("0")


def test_unsupported_margin_is_unavailable_instead_of_fabricated():
    adapter = VaultMarketObservationAdapter(_Sidecars({
        "ACME": {"quant_signals": {"revenue_growth_yoy_pct": 0}}
    }))
    assert adapter.get_financial_metric("ACME", "operating_margin") is None
    assert adapter.get_financial_metric("ACME", "gross_margin") is None


def test_snapshot_reads_the_source_once_and_new_snapshots_see_changes():
    class _Counting(_Sidecars):
        reads = 0

        def get_all_equity_sidecars(self):
            self.reads += 1
            return self.values

    source = _Counting({"ACME": {"quant_signals": {"fcf_margin_pct": 5}, "catalysts": [{"name": "Q4", "date": "2027-01-20"}]}})
    adapter = VaultMarketObservationAdapter(source)
    first = adapter.snapshot()
    assert source.reads == 0
    assert first.get_financial_metric("ACME", "fcf_margin") == Decimal("5")
    assert first.get_financial_metric("OTHER", "fcf_margin") is None
    assert first.get_upcoming_catalyst_date("ACME", "Q4") == "2027-01-20"
    assert source.reads == 1

    source.values = {"ACME": {"quant_signals": {"fcf_margin_pct": 7}}}
    assert adapter.snapshot().get_financial_metric("ACME", "fcf_margin") == Decimal("7")
    assert source.reads == 2


def test_watchdog_scan_reads_sidecars_once_for_all_claims(monkeypatch):
    from types import SimpleNamespace

    import application.thesis.thesis_service as service_module

    class _Counting(_Sidecars):
        reads = 0

        def get_all_equity_sidecars(self):
            self.reads += 1
            return self.values

    source = _Counting({t: {"quant_signals": {"fcf_margin_pct": 5, "pe_ratio": 20}} for t in ("AAA", "BBB")})
    claims = [
        SimpleNamespace(
            ticker=ticker,
            falsifiers=[SimpleNamespace(metric_name="fcf_margin"), SimpleNamespace(metric_name="pe_ratio")],
            linked_catalysts=[SimpleNamespace(catalyst_id="c1", event_name="Q4")],
        )
        for ticker in ("AAA", "BBB")
    ]
    seen = {}
    monkeypatch.setattr(service_module.ThesisEvaluator, "evaluate_claim",
                        lambda claim, observed_metrics, **_: seen.update({claim.ticker: observed_metrics}) or [])
    service = service_module.ThesisApplicationService(None, market_observer=VaultMarketObservationAdapter(source))
    monkeypatch.setattr(service, "list_active_theses", lambda: claims)

    assert service.run_watchdog_scan() == []
    assert seen == {t: {"fcf_margin": Decimal("5"), "pe_ratio": Decimal("20")} for t in ("AAA", "BBB")}
    assert source.reads == 1
