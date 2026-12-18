"""Test portfolio_tools: recalc, execute_trade, record_income — ใช้ Vault แยกผ่าน tmp_path"""
import json

import pytest


class TestPerformanceSnapshotCashAggregation:
    def test_cash_balance_includes_cash_usd_in_thb_equivalent(
        self, isolated_portfolio, monkeypatch, tmp_vault
    ):
        """Anti-Drift §3.2: Cash_Balance ใน CSV ต้องรวม CASH_USD × fx
        ไม่งั้น downstream consumer (chart, report) จะเห็น
        Cash_Balance + non_cash ≠ Total_NAV → drift
        """
        pt = isolated_portfolio
        # ฝาก THB และ USD ทั้ง 2 pot
        pt._update_fx_rate_locked(36.5)
        pt._manage_cash_flow_locked(100_000.0, "deposit", "THB")
        pt._manage_cash_flow_locked(1_000.0, "deposit", "USD")
        # fx = 36.5 → 1000 USD = 36,500 THB

        result = pt.record_performance_snapshot.invoke({"refresh_prices": False})
        assert "[PERF]" in result
        # Cash ต้องเป็น 100,000 + 1000*36.5 = 136,500
        assert "136,500.00" in result

        # Verify CSV row directly
        import csv
        import tools.portfolio.performance as perf_mod
        csv_path = perf_mod._get_performance_filepath("default")
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        last = rows[-1]
        assert float(last["Cash_Balance"]) == pytest.approx(136_500.0)
        # Invariant: Cash_Balance ต้อง == Total_NAV เมื่อไม่มี non-cash holdings
        assert float(last["Cash_Balance"]) == pytest.approx(float(last["Total_NAV"]))


class TestReadPerformanceHistory:
    def test_no_file_returns_error_msg(self, isolated_portfolio):
        pt = isolated_portfolio
        result = pt.read_performance_history.invoke({"days": 30})
        data = json.loads(result)
        assert "error" in data and "ยังไม่มี" in data["error"]

    def test_invalid_days_raises(self, isolated_portfolio):
        pt = isolated_portfolio
        result = pt.read_performance_history.invoke({"days": 0})

        assert isinstance(result, str) and result.startswith("Error:")
        assert "days" in result
    def test_metrics_calculation(self, isolated_portfolio, tmp_vault):
        pt = isolated_portfolio
        # เขียน CSV ตรงๆ ด้วย rows ที่ควบคุมได้ — เลี่ยง yfinance + simulate trend
        import csv
        import tools.portfolio.performance as perf_mod
        csv_path = perf_mod._get_performance_filepath("default")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Date", "Total_NAV", "Total_Cost", "Unrealized_PnL", "Cash_Balance"])
            # Trend: up → peak → drawdown
            for date, nav in [
                ("2026-04-01", 1_000_000),
                ("2026-04-02", 1_050_000),
                ("2026-04-03", 1_080_000),  # peak
                ("2026-04-04", 1_020_000),  # -5.56% from peak
                ("2026-04-05", 1_050_000),
            ]:
                w.writerow([date, f"{nav:.2f}", f"{nav:.2f}", "0.00", f"{nav:.2f}"])

        result = pt.read_performance_history.invoke({"days": 30})
        data = json.loads(result)
        assert data["n_observations"] == 5
        assert data["first_nav"] == 1_000_000.0
        assert data["latest_nav"] == 1_050_000.0
        assert data["change_abs"] == 50_000.0
        assert data["change_pct"] == pytest.approx(5.0)
        assert data["max_nav"] == 1_080_000.0
        assert data["min_nav"] == 1_000_000.0
        # max_drawdown: peak 1.08M → trough 1.02M = (1.02-1.08)/1.08 × 100 = -5.5556%
        assert data["max_drawdown_pct"] == pytest.approx(-5.56, abs=0.01)

    def test_tail_days(self, isolated_portfolio, tmp_vault):
        pt = isolated_portfolio
        import csv
        import tools.portfolio.performance as perf_mod
        csv_path = perf_mod._get_performance_filepath("default")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Date", "Total_NAV", "Total_Cost", "Unrealized_PnL", "Cash_Balance"])
            for i in range(10):
                w.writerow([f"2026-04-{i+1:02d}", f"{1_000_000 + i*1000:.2f}", "0.00", "0.00", "0.00"])

        result = pt.read_performance_history.invoke({"days": 3})
        data = json.loads(result)
        assert data["n_observations"] == 3
        # tail 3: เริ่ม 2026-04-08 (NAV 1_007_000), จบ 2026-04-10 (NAV 1_009_000)
        assert data["first_date"] == "2026-04-08"
        assert data["latest_date"] == "2026-04-10"



import pytest
import tools.portfolio.performance as performance
import csv

class TestComputeTotalCost:
    def test_compute_total_cost_usd_and_thb(self, isolated_portfolio):
        pt = isolated_portfolio
        post, state = pt._load_or_init()
        # Add a USD holding
        h_usd = pt.Holding(symbol="AAPL", asset_type="Stock", units=10, avg_cost_usd=150.0, current_price_usd=200.0)
        # Add a THB holding
        h_thb = pt.Holding(symbol="PTT", asset_type="Stock", units=100, avg_cost_thb=30.0, current_price_thb=35.0)
        state.holdings.extend([h_usd, h_thb])
        
        # 10 * 150 * 36.5 = 54750
        # 100 * 30 = 3000
        # total = 57750
        cost = performance._compute_total_cost(state, current_fx=36.5)
        assert cost == pytest.approx(57750.0)

class TestPerformanceSnapshotAddons:
    def test_snapshot_refresh_prices(self, isolated_portfolio, monkeypatch):
        pt = isolated_portfolio
        import tools.portfolio.prices as prices
        monkeypatch.setattr(prices, "_refresh_prices", lambda state: {"PTT": "ok"})
        result = pt.record_performance_snapshot.func(refresh_prices=True)
        assert "[PERF]" in result

    def test_snapshot_lock_timeout(self, isolated_portfolio, monkeypatch):
        pt = isolated_portfolio
        class DummyLock:
            def __enter__(self):
                from filelock import Timeout
                raise Timeout("mock")
            def __exit__(self, exc_type, exc_val, exc_tb):
                pass
        monkeypatch.setattr("tools.portfolio.performance._get_portfolio_lock", lambda pid="default": DummyLock())
        
        result = pt.record_performance_snapshot.func()

        assert isinstance(result, str)
        assert "lock" in result.lower()
class TestReadPerformanceHistoryAddons:
    def test_empty_csv(self, isolated_portfolio, tmp_vault):
        pt = isolated_portfolio
        import tools.portfolio.performance as perf_mod
        csv_path = perf_mod._get_performance_filepath("default")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Date", "Total_NAV", "Total_Cost", "Unrealized_PnL", "Cash_Balance"])
            # No data rows
            
        result = pt.read_performance_history.func()
        import json
        data = json.loads(result)
        assert "error" in data
        assert "ว่างเปล่า" in data["error"]

    def test_snapshot_7_columns(self, isolated_portfolio, tmp_vault):
        pt = isolated_portfolio
        pt._manage_cash_flow_locked(50_000.0, "deposit", "THB")
        pt.record_income.invoke({"income_type": "Interest", "amount_thb": 1500.0})

        result = pt.record_performance_snapshot.invoke({"refresh_prices": False})
        assert "[PERF]" in result

        import csv
        import tools.portfolio.performance as perf_mod
        csv_path = perf_mod._get_performance_filepath("default")
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.reader(f))

        header = rows[0]
        assert header == perf_mod._PERFORMANCE_LOG_HEADER
        data_row = rows[-1]
        assert len(data_row) == len(perf_mod._PERFORMANCE_LOG_HEADER)
        assert float(data_row[6]) == pytest.approx(1500.0)  # Passive_Income_YTD

    def test_snapshot_date_and_ytd_share_local_date(self, isolated_portfolio, tmp_vault, monkeypatch):
        """01:00 local on 1 Jan in Bangkok is still 31 Dec in UTC: Date and YTD must agree."""
        from datetime import datetime as real_dt, timedelta, timezone as tz
        import tools.portfolio.performance as perf_mod
        import tools.portfolio.domain.calculations as calc_mod

        bangkok = tz(timedelta(hours=7))

        class FrozenDatetime(real_dt):
            @classmethod
            def now(cls, tzinfo=None):
                utc = real_dt(2026, 12, 31, 18, 0, tzinfo=tz.utc)
                return cls.fromtimestamp(utc.timestamp(), tzinfo) if tzinfo else utc.astimezone(bangkok)

            def astimezone(self, tzinfo=None):
                return real_dt.astimezone(self, tzinfo or bangkok)

        seen = {}
        real_ytd = calc_mod.compute_realized_pnl_ytd

        def spy_ytd(rows, as_of_date):
            seen["as_of"] = as_of_date
            return real_ytd(rows, as_of_date)

        monkeypatch.setattr(perf_mod, "datetime", FrozenDatetime)
        monkeypatch.setattr(calc_mod, "compute_realized_pnl_ytd", spy_ytd)
        pt = isolated_portfolio
        pt._manage_cash_flow_locked(1_000.0, "deposit", "THB")
        pt.record_performance_snapshot.invoke({"refresh_prices": False})

        import csv
        with perf_mod._get_performance_filepath("default").open("r", encoding="utf-8") as f:
            row = list(csv.DictReader(f))[-1]
        assert row["Date"] == "2027-01-01"
        assert seen["as_of"] == "2027-01-01"
        assert row["Cutoff_UTC"].startswith("2026-12-31T18:00")

    def test_snapshot_header_migration(self, isolated_portfolio, tmp_vault):
        pt = isolated_portfolio
        import csv
        import tools.portfolio.performance as perf_mod
        csv_path = perf_mod._get_performance_filepath("default")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Date", "Total_NAV", "Total_Cost", "Unrealized_PnL", "Cash_Balance"])
            w.writerow(["2026-01-01", "100000.00", "80000.00", "20000.00", "100000.00"])

        pt._manage_cash_flow_locked(60_000.0, "deposit", "THB")
        pt.record_performance_snapshot.invoke({"refresh_prices": False})

        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.reader(f))

        header = rows[0]
        assert header == perf_mod._PERFORMANCE_LOG_HEADER
        old_row = rows[1]
        assert old_row[0] == "2026-01-01"
        assert len(old_row) == len(perf_mod._PERFORMANCE_LOG_HEADER)
        assert old_row[5] == "" and old_row[6] == ""

        # Structured history read check
        import tools.portfolio.performance as perf
        history = perf.get_structured_performance_history()
        assert len(history) == 2
        assert history[0]["Date"] == "2026-01-01"
        assert history[0]["Realized_PnL_YTD"] is None
        assert history[0]["Accrued_Dividend_Receivable_THB"] == 0.0
        assert history[0]["Economic_NAV_THB"] == 100_000.0
        assert history[1]["Realized_PnL_YTD"] == 0.0

    def test_r07_economic_nav_persistence_roundtrip_and_xd_return_continuity(self, isolated_portfolio, tmp_vault):
        """R07 regression: persist Accrued_Dividend_Receivable_THB & Economic_NAV_THB and keep XD-to-pay return continuity."""
        from tools.portfolio.adapters.markdown.performance_adapter import MarkdownPerformanceAdapter
        import tools.portfolio.performance as perf

        adapter = MarkdownPerformanceAdapter()
        # Day 1 pre-XD: NAV 350,000, accrued 0 -> Economic 350,000
        adapter.upsert_snapshot("default", {
            "Date": "2026-03-04",
            "Total_NAV_THB": "350000.00",
            "Total_Cost": "300000.00",
            "Unrealized_PnL": "50000.00",
            "Cash_Balance": "0.00",
            "Realized_PnL_YTD": "0.00",
            "Passive_Income_YTD": "0.00",
            "Accrued_Dividend_Receivable_THB": "0.00",
            "Economic_NAV_THB": "350000.00",
            "Flow_Coverage_Status": "COMPLETE",
            "Net_External_Flow_THB": "0.00",
        })
        # Day 2 XD: market price drops 10,800 (Total_NAV_THB=339,200), accrued=10,800 -> Economic 350,000
        adapter.upsert_snapshot("default", {
            "Date": "2026-03-05",
            "Total_NAV_THB": "339200.00",
            "Total_Cost": "300000.00",
            "Unrealized_PnL": "39200.00",
            "Cash_Balance": "0.00",
            "Realized_PnL_YTD": "0.00",
            "Passive_Income_YTD": "0.00",
            "Accrued_Dividend_Receivable_THB": "10800.00",
            "Economic_NAV_THB": "350000.00",
            "Flow_Coverage_Status": "COMPLETE",
            "Net_External_Flow_THB": "0.00",
        })
        # Day 3 Pay date: settled cash +10,800 (Total_NAV_THB=350,000), accrued=0 -> Economic 350,000
        adapter.upsert_snapshot("default", {
            "Date": "2026-03-25",
            "Total_NAV_THB": "350000.00",
            "Total_Cost": "300000.00",
            "Unrealized_PnL": "50000.00",
            "Cash_Balance": "10800.00",
            "Realized_PnL_YTD": "0.00",
            "Passive_Income_YTD": "10800.00",
            "Accrued_Dividend_Receivable_THB": "0.00",
            "Economic_NAV_THB": "350000.00",
            "Flow_Coverage_Status": "COMPLETE",
            "Net_External_Flow_THB": "0.00",
        })

        structured = perf.get_structured_performance_history()
        assert len(structured) == 3
        assert structured[1]["Accrued_Dividend_Receivable_THB"] == 10800.0
        assert structured[1]["Economic_NAV_THB"] == 350000.0

        summary = json.loads(perf.read_performance_history.invoke({"days": 30}))
        assert summary["nav_basis"] == "economic_nav"
        assert summary["first_economic_nav"] == 350000.0
        assert summary["latest_economic_nav"] == 350000.0
        assert summary["max_drawdown_pct"] == 0.0
        assert summary["change_abs"] == 0.0


class TestPortfolioAttributionServiceWiring:
    def test_single_and_multi_period_brinson_attribution(self, isolated_portfolio):
        """Step 3.2: PortfolioPerformanceService exposes single & Carino multi-period Brinson attribution."""
        from tools.portfolio.service import PortfolioService

        pt = isolated_portfolio
        pt._manage_cash_flow_locked(100_000.0, "deposit", "THB")
        perf_service = PortfolioService()._perf_service

        bucket_report = perf_service.compute_portfolio_bucket_attribution(
            portfolio_id="default",
            benchmark_weights={"core_equities": 0.6, "defensive": 0.2, "cash": 0.2},
            portfolio_returns={"core_equities": 0.0, "defensive": 0.0, "cash": 0.01},
            benchmark_returns={"core_equities": 0.08, "defensive": 0.02, "cash": 0.01},
        )
        assert bucket_report["is_reconciled"] is True
        assert bucket_report["cash_drag_effect"] < 0.0
        assert len(bucket_report["rows"]) == 3

        multi = perf_service.compute_multi_period_attribution(
            [
                {
                    "buckets": [
                        {
                            "bucket_id": "core_equities",
                            "bucket_name": "Core Equities",
                            "portfolio_weight": 0.7,
                            "benchmark_weight": 0.6,
                            "portfolio_return": 0.10,
                            "benchmark_return": 0.06,
                        },
                        {
                            "bucket_id": "cash",
                            "bucket_name": "Cash",
                            "portfolio_weight": 0.3,
                            "benchmark_weight": 0.4,
                            "portfolio_return": 0.01,
                            "benchmark_return": 0.01,
                        },
                    ]
                },
                {
                    "buckets": [
                        {
                            "bucket_id": "core_equities",
                            "bucket_name": "Core Equities",
                            "portfolio_weight": 0.6,
                            "benchmark_weight": 0.6,
                            "portfolio_return": 0.04,
                            "benchmark_return": 0.02,
                        },
                        {
                            "bucket_id": "cash",
                            "bucket_name": "Cash",
                            "portfolio_weight": 0.4,
                            "benchmark_weight": 0.4,
                            "portfolio_return": 0.01,
                            "benchmark_return": 0.01,
                        },
                    ]
                },
            ]
        )
        assert multi["period_count"] == 2
        assert multi["is_reconciled"] is True
        assert multi["net_active_return"] > 0.0



class TestBucketAttributionRequiresPeriodReturns:
    def test_missing_returns_are_rejected_not_defaulted(self, isolated_portfolio):
        """C3: since-inception return is not a period return and a missing benchmark is not 0%."""
        from tools.portfolio.service import PortfolioService

        pt = isolated_portfolio
        pt._manage_cash_flow_locked(100_000.0, "deposit", "THB")
        perf_service = PortfolioService()._perf_service

        with pytest.raises(ValueError, match="benchmark_returns missing for .*defensive"):
            perf_service.compute_portfolio_bucket_attribution(
                portfolio_id="default",
                benchmark_weights={"core_equities": 0.6, "defensive": 0.2, "cash": 0.2},
                portfolio_returns={"core_equities": 0.0, "defensive": 0.0, "cash": 0.01},
                benchmark_returns={"core_equities": 0.08, "cash": 0.01},
            )
        with pytest.raises(ValueError, match="portfolio_returns missing"):
            perf_service.compute_portfolio_bucket_attribution(
                portfolio_id="default",
                benchmark_weights={"core_equities": 0.6, "defensive": 0.2, "cash": 0.2},
                benchmark_returns={"core_equities": 0.08, "defensive": 0.02, "cash": 0.01},
            )
