"""What the round table and NotebookLM are told about a stock whose profit comes and goes."""
from dataclasses import replace

from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
from application.roundtable.context_assembler import RoundtableContextAssembler
from core.equity_analytics.cyclical_text import cyclical_text
from tests.analyses import raw_signals
from tests.unit.test_roundtable_context_and_verifier import _StubProviders
from tools.market.notebooklm.analysis import format_latest_analysis
from tools.market.notebooklm_bundle_builder import EquityExportBundleBuilder

FACTS = {
    "profit_now": "above_usual", "times_margin_fell_hard": 4, "pe_now": 6.1, "pe_if_profit_were_average": 27.1,
    "pe_if_margin_were_usual": 19.1, "price_to_book_now": 4.23, "price_to_book_usual": 1.84,
}
DETAIL = {"ticker": "ZZT", "market": "US", "company_name": "Test Chips", "quant_signals": {"raw_analysis_price": 50.0}}


def _packet(detail):
    return RoundtableContextAssembler(providers=_StubProviders(equity_map={"ZZT": detail})).assemble(
        session_id="s1", agenda_prompt="$ZZT น่าสนใจไหม", context_refs=[],
    )


def test_the_round_table_reads_it_and_may_quote_its_figures():
    told, plain = str(_packet({**DETAIL, "cyclical_business": FACTS})), str(_packet(DETAIL))
    assert cyclical_text(FACTS) in told and "pe_if_profit_were_average=27.1" in told and "price_to_book_usual=1.84" in told
    assert "วัฏจักร อัตรากำไร" not in plain and "pe_if_profit" not in plain


def test_notebooklm_gets_it_in_the_analysis_and_in_the_data(tmp_path):
    snapshot = EquityCorpusSnapshot(ticker="ZZT", market="US", snapshot_at="2027-01-02T12:00:00Z", latest_analysis={**DETAIL, "quant_signals": raw_signals("ZZT")}, cyclical_business=FACTS)
    assert cyclical_text(FACTS) in format_latest_analysis(snapshot)
    assert "วัฏจักร อัตรากำไร" not in format_latest_analysis(replace(snapshot, cyclical_business=None))
    folder, with_it, _ = EquityExportBundleBuilder(tmp_path).build_bundle("one", snapshot)
    _, without, _ = EquityExportBundleBuilder(tmp_path).build_bundle("two", replace(snapshot, cyclical_business=None))
    assert with_it != without
    assert any("pe_if_profit_were_average" in file.read_text(encoding="utf-8") for file in folder.rglob("*.json"))
