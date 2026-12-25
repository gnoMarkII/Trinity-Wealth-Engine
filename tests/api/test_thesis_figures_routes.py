"""The page can read what each thesis rule was checked against and save a company figure."""
from tests.unit.thesis.test_quarter_figures import RECENT, desk  # noqa: F401 (fixture)


def test_routes_show_and_save_figures(desk, authed_client):
    from api.dependencies import get_thesis_service

    app = authed_client.app
    app.dependency_overrides[get_thesis_service] = lambda: desk.service
    try:
        body = {"metric_name": "datacenter_revenue", "value": "107.6", "in_billions": True, "period": "FY27 Q3",
                "period_end": RECENT.isoformat(), "source_url": "https://example.com/q3"}

        def post(ticker="NVDA", **change):
            return authed_client.post(f"/api/thesis/{ticker}/figures", json={**body, **change})

        saved = post()
        assert saved.status_code == 200
        rows = {r["metric_name"]: r for r in authed_client.get("/api/thesis/NVDA/readings").json()}
        assert rows == {r["metric_name"]: r for r in saved.json()}
        assert (rows["datacenter_revenue"]["value"], rows["datacenter_revenue"]["state"]) == ("107600000000.0", "ok")
        assert rows["gross_margin"]["state"] == "unchecked"
        assert post(ticker="MSFT").status_code == 404
        assert post(metric_name="gross_margin").status_code == 422
        assert post(source_url="javascript:alert(1)").status_code == 422
        assert authed_client.get("/api/thesis/MSFT/readings").json() == []
    finally:
        app.dependency_overrides.pop(get_thesis_service, None)
