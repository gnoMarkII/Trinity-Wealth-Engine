"""The macro figures as they stood on a past day, and what was revised since."""
from application.macro.vintage_service import MacroVintageApplicationService


def test_a_past_day_sees_the_figure_published_by_then():
    walk = MacroVintageApplicationService().get_vintage_walk(cutoff_date="2026-06-10")
    assert len(walk) >= 2
    rows = [r for r in walk if r.series_id == "SYN_PAYROLL" and r.observation_date == "2026-04-01"]
    assert len(rows) == 1
    row = rows[0]
    assert (row.selected_vintage_date, row.asof_value) == ("2026-06-05", 148)
    assert (row.latest_vintage_date, row.latest_value) == ("2026-07-03", 151)
    assert row.revision_after_cutoff == 3
    assert row.status == "REVIEW_REQUIRED"
