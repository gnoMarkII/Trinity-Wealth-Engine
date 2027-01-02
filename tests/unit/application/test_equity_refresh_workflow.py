from dataclasses import replace
import json
from unittest.mock import MagicMock

import pytest

from agents.pipelines.equity_refresh_adapter import DefaultEquitySynthesizerAdapter
from application.equity.refresh_ports import EquityRefreshPorts
from application.equity.refresh_workflow import (
    EquityRefreshPayload,
    execute_equity_refresh_workflow,
)
from core.equity_analytics.narrative_check import MISMATCH_CODE, NarrativeMismatchError
from schemas.micro_quant_schemas import (
    AtomicMarketSnapshot,
    EquityNarrativeOutput,
    QuantSignals,
    QuantSignalsFailureResult,
)


def _make_mock_signals():
    return QuantSignals(
        ticker="FTNT",
        market="US",
        currency="USD",
        company_name="Fortinet, Inc.",
        as_of_date="2026-08-27",
        evaluated_at="2026-08-27T10:00:00Z",
        quality_score=76.0,
        atomic_market_snapshot=AtomicMarketSnapshot(
            analysis_price=172.78,
            analysis_price_as_of="2026-08-27",
            price_source="ohlcv_close",
            latest_ohlcv_close=172.78,
            latest_ohlcv_date="2026-08-27",
            shares_outstanding=733713653,
            market_cap=126771044069.69,
            retrieved_at="2026-08-27T10:00:00Z",
        ),
    )


def _build_ports(
    *,
    quant_output,
    preflight=(True, "Ready"),
    narrative=None,
    news_text="Mock news text",
    vault_text="Historical note",
):
    quant = MagicMock()
    quant.compute_signals.return_value = quant_output

    news = MagicMock()
    news.fetch_news.return_value = news_text

    vault = MagicMock()
    vault.compute_thesis_delta.return_value = None
    vault.load_portfolio_holding_context.return_value = None
    vault.search_memories.return_value = vault_text

    synthesizer = MagicMock()
    synthesizer.check_preflight.return_value = preflight
    synthesizer.synthesize_narrative.return_value = narrative
    synthesizer.classify_exception.side_effect = lambda exc: ("LLM_ERROR", str(exc))

    return EquityRefreshPorts(quant=quant, news=news, vault=vault, synthesizer=synthesizer)


def test_equity_refresh_workflow_llm_unavailable_yields_done_with_warnings():
    job_repo = MagicMock()
    mock_signals = _make_mock_signals()
    ports = _build_ports(
        quant_output=mock_signals.model_dump_json(),
        preflight=(False, "Connection refused"),
    )

    payload = EquityRefreshPayload(
        ticker="FTNT", market="US", save_to_vault=True, narrative_requested=True
    )
    status, error_msg = execute_equity_refresh_workflow(
        payload, job_repo, job_id="job-123", ports=ports
    )

    assert status == "done_with_warnings"
    assert error_msg == "Numbers refreshed; narrative unavailable"
    assert ports.vault.write_sidecar.call_count >= 1

    last_call_output = ports.vault.write_sidecar.call_args[0][0]
    assert last_call_output.narrative_status == "unavailable"
    assert last_call_output.error_code == "LLM_UNAVAILABLE"
    assert "กำลังสร้าง" not in last_call_output.base_case_summary
    assert "LLM_UNAVAILABLE" in last_call_output.narrative_analysis
    assert last_call_output.quant_signals.atomic_market_snapshot.analysis_price == 172.78


def test_a_text_that_contradicts_the_figures_is_hidden_with_the_reason():
    signals = _make_mock_signals()
    ports = _build_ports(quant_output=signals.model_dump_json())
    ports.synthesizer.synthesize_narrative.side_effect = NarrativeMismatchError(["ข้อความเขียน ROIC ผิด"])
    ports.synthesizer.classify_exception.side_effect = DefaultEquitySynthesizerAdapter().classify_exception

    status, message = execute_equity_refresh_workflow(
        EquityRefreshPayload(ticker="FTNT", market="US", save_to_vault=True, narrative_requested=True),
        MagicMock(), job_id="job-123", ports=ports,
    )

    saved = ports.vault.write_sidecar.call_args[0][0]
    assert status == "done_with_warnings" and MISMATCH_CODE in message
    assert (saved.narrative_status, saved.error_code) == ("unavailable", MISMATCH_CODE)
    assert "ROIC ผิด" in saved.narrative_analysis and "ซ่อนบทวิเคราะห์" in saved.base_case_summary
    assert saved.quant_signals.atomic_market_snapshot.analysis_price == 172.78


def test_equity_refresh_workflow_happy_path():
    job_repo = MagicMock()
    mock_signals = _make_mock_signals()
    mock_narrative = EquityNarrativeOutput(
        narrative_analysis="Fortinet demonstrates strong SASE expansion.",
        base_case_summary="Target price $180 based on cash flow visibility.",
    )
    ports = _build_ports(
        quant_output=mock_signals.model_dump_json(),
        preflight=(True, "Ready"),
        narrative=mock_narrative,
        news_text="Latest earnings beat",
    )

    payload = EquityRefreshPayload(
        ticker="FTNT", market="US", save_to_vault=True, narrative_requested=True
    )
    status, error_msg = execute_equity_refresh_workflow(
        payload, job_repo, job_id="job-123", ports=ports
    )

    assert status == "done"
    assert error_msg is None
    last_call_output = ports.vault.write_sidecar.call_args[0][0]
    assert last_call_output.narrative_status == "available"
    assert last_call_output.narrative_analysis == "Fortinet demonstrates strong SASE expansion."


def test_equity_refresh_workflow_quant_failure_yields_error():
    job_repo = MagicMock()
    failure_dto = QuantSignalsFailureResult(
        run_status="error",
        ticker="BADTICKER",
        market="US",
        error_code="DATA_PROVIDER_UNAVAILABLE",
        error_message="Could not fetch quotes",
        evaluated_at="2026-08-27T10:00:00Z",
    )
    ports = _build_ports(quant_output=failure_dto.model_dump_json())

    payload = EquityRefreshPayload(ticker="BADTICKER", market="US", save_to_vault=True)
    status, error_msg = execute_equity_refresh_workflow(
        payload, job_repo, job_id="job-123", ports=ports
    )

    assert status == "error"
    assert "DATA_PROVIDER_UNAVAILABLE" in error_msg


@pytest.mark.parametrize("cyclical", [{"profit_now": "above_usual", "pe_now": 6.1}, None])
def test_the_ai_is_told_that_a_stock_is_cyclical_and_the_figures_stay_as_they_are(cyclical):
    signals = _make_mock_signals()
    ports = replace(
        _build_ports(quant_output=signals.model_dump_json(), narrative=MagicMock(narrative_analysis="ข้อความ", base_case_summary="สรุป")),
        cyclical_business=lambda ticker: cyclical if ticker == "FTNT" else None,
    )
    status, _ = execute_equity_refresh_workflow(
        EquityRefreshPayload(ticker="FTNT", market="US", save_to_vault=True, narrative_requested=True), MagicMock(), job_id="job-123", ports=ports,
    )
    told = json.loads(ports.synthesizer.synthesize_narrative.call_args.kwargs["quant_json"])
    saved = ports.vault.write_sidecar.call_args[0][0]
    assert status == "done" and told.get("cyclical_business") == cyclical
    assert "cyclical_business" not in saved.model_dump_json()
