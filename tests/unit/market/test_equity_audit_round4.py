"""Regression tests for the peripheral equity audit (guidance, insider clusters, report currency, bundle labels)."""
from datetime import date, datetime, timezone

from schemas.micro_quant_schemas import QuantSignals
from tools.market.guidance_engine import _parse_quarter_tag, extract_verified_earnings_guidance
from tools.market.ownership import compute_canonical_insider_conviction
from tools.market.peer_valuation import _SECTOR_PEER_BASKETS

_AS_OF = datetime(2026, 9, 1, tzinfo=timezone.utc)


def _note(tmp_path, ticker, name, period, call_date, guidance_yaml, body):
    d = tmp_path / "30_Knowledge_Base" / "Stocks" / ticker / "Earnings"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(
        f'---\ndate: "{call_date}"\nperiod: "{period}"\nguidance:\n{guidance_yaml}---\n{body}\n', encoding="utf-8"
    )


_RECENT = date.today().replace(day=1).isoformat()


# ---------------------------------------------------------------- guidance period direction
def test_quarter_tags_parse_every_naming_style():
    assert _parse_quarter_tag("Q3 2026") == (2026, 3)
    assert _parse_quarter_tag("2026-Q2") == (2026, 2)
    assert _parse_quarter_tag("Q2_2026_FTNT_Earnings_Call.md") == (2026, 2)
    assert _parse_quarter_tag("2025-12-31") == (2025, 4)


def test_call_newer_than_annual_report_is_current_not_lagging(tmp_path):
    _note(
        tmp_path, "ACME", "Q3_2026_ACME.md", "Q3 2026", _RECENT,
        "  operating_margin_trajectory: expanding\n  key_executive_quotes:\n"
        "    - \"We expect operating margin to expand next year.\"\n",
        "We expect operating margin to expand next year.",
    )
    ctx, flags = extract_verified_earnings_guidance("ACME", "2025-12-31", vault_base=tmp_path)
    assert ctx.status == "available"
    assert ctx.operating_margin_trajectory == "expanding"
    assert not any(f.startswith("transcript_lags_reported_period") for f in flags)


def test_newest_call_wins_over_one_matching_the_annual_period(tmp_path):
    q = "  key_executive_quotes:\n    - \"Revenue will grow 10% next year.\"\n  revenue_growth_guidance_pct: {g}\n"
    _note(tmp_path, "ACME", "Q4_2025_ACME.md", "Q4 2025", "2026-02-01", q.format(g=5.0), "Revenue will grow 10% next year.")
    _note(tmp_path, "ACME", "Q3_2026_ACME.md", "Q3 2026", _RECENT, q.format(g=10.0), "Revenue will grow 10% next year.")
    ctx, _ = extract_verified_earnings_guidance("ACME", "2025-12-31", vault_base=tmp_path)
    assert ctx.fiscal_quarter == "Q3 2026" and ctx.revenue_growth_guidance_pct == 10.0


def test_old_transcript_is_flagged_stale_and_not_scored(tmp_path):
    _note(
        tmp_path, "ACME", "Q1_2025_ACME.md", "Q1 2025", "2025-04-30",
        "  revenue_growth_guidance_pct: 8.0\n  key_executive_quotes:\n    - \"Revenue growth of 8% this year.\"\n",
        "Revenue growth of 8% this year.",
    )
    ctx, flags = extract_verified_earnings_guidance("ACME", None, vault_base=tmp_path)
    assert ctx.status == "partial"
    assert any(f.startswith("stale_earnings_transcript:") for f in flags)


# ---------------------------------------------------------------- quote-bound claims
def test_each_claim_binds_to_a_quote_about_that_metric(tmp_path):
    _note(
        tmp_path, "ACME", "Q3_2026_ACME.md", "Q3 2026", _RECENT,
        "  billings_guidance_range_usd: [1100000000, 1300000000]\n  prior_fy_billings_usd: 1000000000\n"
        "  non_gaap_operating_margin_range_pct: [30.0, 32.0]\n  key_executive_quotes:\n"
        "    - \"Billings should reach $1.1-$1.3 billion.\"\n"
        "    - \"Non-GAAP operating margin of 30%-32%.\"\n",
        "Billings should reach $1.1-$1.3 billion. Non-GAAP operating margin of 30%-32%.",
    )
    ctx, _ = extract_verified_earnings_guidance("ACME", None, vault_base=tmp_path)
    by_metric = {c.metric_name: c.quote_text for c in ctx.verified_claims}
    assert "Billings" in by_metric["billings_growth_guidance_pct"]
    assert "operating margin" in by_metric["non_gaap_operating_margin_midpoint_pct"]


def test_claim_without_a_matching_quote_is_dropped_not_given_placeholder_text(tmp_path):
    _note(
        tmp_path, "ACME", "Q3_2026_ACME.md", "Q3 2026", _RECENT,
        "  revenue_guidance_range_usd: [1200000000, 1400000000]\n  prior_fy_revenue_usd: 1000000000\n"
        "  key_executive_quotes:\n    - \"Customer demand stayed healthy across regions.\"\n",
        "Customer demand stayed healthy across regions.",
    )
    ctx, flags = extract_verified_earnings_guidance("ACME", None, vault_base=tmp_path)
    assert ctx.revenue_growth_guidance_pct is None
    assert not ctx.verified_claims
    assert "unverified_guidance_metric_dropped:revenue_growth_guidance_pct" in flags


# ---------------------------------------------------------------- insider clusters
def _p(owner, title, day, cik=None):
    return {"transaction_date": f"2026-08-{day:02d}", "transaction_code": "P", "shares": 1000, "price_per_share": 50.0,
            "officer_title": title, "is_c_suite": True, "reporting_owner_name": owner, "reporting_owner_cik": cik}


def test_one_ceo_buying_twice_is_not_a_cluster():
    txs = [_p("Jane Roe", "Chief Executive Officer", 10, cik="001"), _p("Jane Roe", "Chief Executive Officer", 12, cik="001")]
    res, _ = compute_canonical_insider_conviction("ACME", canonical_transactions=txs, as_of=_AS_OF)
    assert res.status == "moderate_buying"
    assert res.open_market_p_count_90d == 2


def test_two_different_executives_buying_is_a_cluster():
    txs = [_p("Jane Roe", "Chief Executive Officer", 10, cik="001"), _p("John Doe", "Chief Financial Officer", 12, cik="002")]
    res, _ = compute_canonical_insider_conviction("ACME", canonical_transactions=txs, as_of=_AS_OF)
    assert res.status == "bullish_cluster"


def test_undated_insider_rows_are_skipped_and_flagged():
    txs = [{**_p("Jane Roe", "Director", 10), "transaction_date": "not-a-date", "is_c_suite": False}]
    res, flags = compute_canonical_insider_conviction("ACME", canonical_transactions=txs, as_of=_AS_OF)
    assert res.open_market_p_count_90d == 0
    assert "insider_undated_rows_skipped:1" in flags


# ---------------------------------------------------------------- peers
def test_us_peer_baskets_cover_every_yahoo_sector_and_match_classification():
    for sector in ("Utilities", "Basic Materials", "Real Estate"):
        assert len(_SECTOR_PEER_BASKETS[sector]) >= 3
    assert "GOOGL" not in _SECTOR_PEER_BASKETS["Technology"]


def test_quant_signals_schema_still_loads():
    qs = QuantSignals(ticker="X", market="TH", evaluated_at="2026-12-19T00:00:00Z", data_quality_flags=[])
    assert qs.market == "TH"


# ---------------------------------------------------------------- roundtable labels
def test_roundtable_piotroski_partial_is_scored_out_of_tested_criteria():
    from application.roundtable.context_assembler import _fmt_piotroski_score

    full = {k: True for k in ("roa_positive", "cfo_positive", "delta_roa_positive", "accrual_quality",
                              "delta_leverage_improved", "delta_liquidity_improved", "no_share_dilution",
                              "delta_gross_margin_improved", "delta_asset_turnover_improved")}
    assert _fmt_piotroski_score({**full, "f_score": 9}) == "9/9"
    partial = {**full, "delta_leverage_improved": None, "delta_liquidity_improved": None,
               "delta_asset_turnover_improved": None, "f_score": 6}
    assert _fmt_piotroski_score(partial) == "6/6 (partial)"
    assert _fmt_piotroski_score({"f_score": None}) == "N/A"


def test_roundtable_sloan_line_shows_high_accruals_not_manipulation():
    from application.roundtable.context_assembler import _format_forensics_line

    line = _format_forensics_line({"earnings_quality_rating": "EARNINGS_MANIPULATION_WARNING",
                                   "sloan_accrual_ratio": 0.15}, None)
    assert "HIGH_ACCRUALS" in line and "EARNINGS_MANIPULATION_WARNING" not in line
