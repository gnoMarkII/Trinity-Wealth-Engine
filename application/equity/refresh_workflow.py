"""Dedicated deterministic Equity Refresh Workflow.

Architecture Layer: application/equity/ (Use Case Orchestration)
Depends exclusively on domain schemas and protocol ports (`EquityRefreshPorts`).
Enforces per-ticker serialization lock and monotonic revision fencing so concurrent
refreshes never clobber a newer numeric revision with a stale narrative write.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import threading
from typing import Any, Dict, Literal, Optional, Tuple

from pydantic import BaseModel

from application.equity.refresh_ports import EquityRefreshPorts
from application.jobs.ports import JobRepositoryPort
from core.equity_analytics.ai_figures import is_needed, is_possible, units_told
from core.equity_analytics.narrative_check import hidden_narrative, text_notes
from core.equity_analytics.net_position import net_position
from schemas.micro_quant_schemas import (
    MicroQuantOutput,
    QuantSignals,
    build_unavailable_sentiment_context,
)

log = logging.getLogger(__name__)

_TICKER_LOCKS_GUARD = threading.Lock()
_TICKER_LOCKS: Dict[str, threading.Lock] = {}
_TICKER_LATEST_REV: Dict[str, int] = {}
_REV_COUNTER = 0


def _get_ticker_lock(ticker: str) -> threading.Lock:
    with _TICKER_LOCKS_GUARD:
        lock = _TICKER_LOCKS.get(ticker)
        if lock is None:
            lock = threading.Lock()
            _TICKER_LOCKS[ticker] = lock
        return lock


def _claim_ticker_revision(ticker: str) -> int:
    global _REV_COUNTER
    with _TICKER_LOCKS_GUARD:
        _REV_COUNTER += 1
        _TICKER_LATEST_REV[ticker] = _REV_COUNTER
        return _REV_COUNTER


def _is_latest_ticker_revision(ticker: str, rev_seq: int) -> bool:
    with _TICKER_LOCKS_GUARD:
        return _TICKER_LATEST_REV.get(ticker, 0) == rev_seq


class EquityRefreshPayload(BaseModel):
    ticker: str
    market: Literal["TH", "US"] = "US"
    save_to_vault: bool = True
    narrative_requested: bool = True


def sanitize_quant_payload_for_llm(signals: QuantSignals | dict[str, Any]) -> dict[str, Any]:
    """Cleans and sanitizes quantitative signals for LLM prompt ingestion.

    - Replaces figures that cannot be true, NaN and Inf among them, with None
    - Tells the unit of every figure whose name does not say it
    - Leaves out what the writer does not need, such as the same amount again in cents
    - Quantizes floats to clean decimals (2-4 decimal places) to prevent 15-decimal token bloat
    - Preserves scorecard, thesis falsifiers, and valuation structures
    - Names the targets of the analysts as theirs
    - Names cash less debt ``net_cash`` or ``net_debt`` instead of leaving it to a minus sign
    - Says that the deltas of the value are money per share, which their names do not
    - Leaves out the second count of insider trades, which has no sales under a plan and so says 0 beside 19
    """
    if hasattr(signals, "model_dump"):
        data = signals.model_dump(mode="json")
    elif isinstance(signals, dict):
        data = dict(signals)
    else:
        return {}

    def _sanitize(obj: Any, name: str = "") -> Any:
        if not is_possible(name, obj):
            return None
        if isinstance(obj, float):
            return round(obj, 4)
        if isinstance(obj, dict):
            if obj.get("net_cash_debt") is not None:
                name, size = net_position(obj["net_cash_debt"])
                obj = {name if k == "net_cash_debt" else k: size if k == "net_cash_debt" else v for k, v in obj.items()}
            if obj.get("margin_delta_per_1pct") is not None or obj.get("macro_yield_shock_100bps_delta") is not None:
                obj = {"unit_of_every_delta": f"{data.get('currency') or 'currency of the price'} per share, not %", **obj}
            return {
                k: _sanitize(v, k)
                for k, v in obj.items()
                if is_needed(k)
            }
        if isinstance(obj, list):
            return [_sanitize(v, name) for v in obj]
        return obj

    if (data.get("insider_conviction") or {}).get("data_status") == "available" and data.get("smart_money_flags"):
        data["smart_money_flags"] = {
            k: v for k, v in data["smart_money_flags"].items() if k not in ("insider_buy_count_90d", "insider_sell_count_90d")
        }
    for name, told in (("upside_pct", "upside_to_mean_target_of_analysts_pct"), ("downside_pct", "change_to_lowest_target_of_analysts_pct")):
        if name in data:  # the AI took them for the upside of the system
            data[told] = data.pop(name)
    sent = _sanitize(data)
    forward, reverse = sent.get("dcf_result"), sent.get("reverse_dcf_result")
    if isinstance(forward, dict) and isinstance(reverse, dict):  # both tell the same checks
        sent["dcf_result"] = {
            k: v for k, v in forward.items()
            if k not in ("sensitivity_summary", "valuation_sanity_audit") or v != reverse.get(k)
        }
    units = units_told(sent)
    return {"units": units, **sent} if units else sent


def _leave_without_narrative(output: Any, code: Optional[str], reasons: Any = ()) -> None:
    """Keep the figures and say why there is no text, instead of leaving "still being written"."""
    output.narrative_status = "unavailable"
    output.error_code = code
    output.narrative_analysis, output.base_case_summary = hidden_narrative(code, reasons)


def _provisional_output(
    ports: EquityRefreshPorts, clean_ticker: str, market: str, signals: QuantSignals,
) -> Tuple[MicroQuantOutput, str, Any, Any]:
    """The figures of this run, with the text still to be written."""
    run_id = (
        signals.evidence_snapshot.metadata.analysis_run_id
        if signals.evidence_snapshot
        else f"run_{clean_ticker}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )
    ev_hash = (
        signals.evidence_snapshot.metadata.snapshot_sha256
        if signals.evidence_snapshot
        else None
    )
    as_of_date = (
        signals.atomic_market_snapshot.analysis_price_as_of
        if signals.atomic_market_snapshot
        else signals.evaluated_at[:10]
    )

    thesis_delta = ports.vault.compute_thesis_delta(
        clean_ticker, signals, current_date=as_of_date
    )
    portfolio_context = ports.vault.load_portfolio_holding_context(
        clean_ticker, market, signals
    )

    provisional_output = MicroQuantOutput(
        ticker=clean_ticker,
        market=market,
        analysis_date=as_of_date,
        quant_signals=signals,
        sentiment_context=build_unavailable_sentiment_context(
            evaluated_at=signals.evaluated_at
        ),
        narrative_analysis="",
        base_case_summary="",
        narrative_status="pending",
        error_code=None,
        numeric_revision_id=run_id,
        evidence_snapshot_hash=ev_hash,
        piotroski_breakdown=signals.piotroski_breakdown,
        reverse_dcf_result=signals.reverse_dcf_result,
        tactical_setup=signals.tactical_setup,
        insider_conviction=signals.insider_conviction,
        earnings_guidance_context=signals.earnings_guidance_context,
        deterministic_scorecard=signals.deterministic_scorecard,
        thesis_falsifiers=signals.thesis_falsifiers,
        evidence_snapshot=signals.evidence_snapshot,
        thesis_delta=thesis_delta,
        portfolio_context=portfolio_context,
    )
    return provisional_output, run_id, thesis_delta, portfolio_context


def _publish_numeric(
    payload: EquityRefreshPayload, job_repo: JobRepositoryPort, job_id: str, ports: EquityRefreshPorts,
    clean_ticker: str, rev_seq: int, run_id: str, provisional_output: MicroQuantOutput,
) -> None:
    if payload.save_to_vault and _is_latest_ticker_revision(clean_ticker, rev_seq):
        try:
            ports.vault.write_sidecar(provisional_output)
            job_repo.append_job_log(
                job_id,
                "persist_numeric",
                f"Numeric revision published successfully ({run_id}) | Narrative pending",
                role="reply",
                label="Persist Numeric",
            )
        except Exception as exc:
            log.warning("Failed to persist provisional sidecar: %s", exc)
            job_repo.append_job_log(
                job_id,
                "persist_numeric",
                f"Warning: Sidecar numeric persist error: {exc}",
                role="reply",
                label="Persist Warning",
            )


def _write_narrative(
    payload: EquityRefreshPayload, job_repo: JobRepositoryPort, job_id: str, ports: EquityRefreshPorts,
    clean_ticker: str, rev_seq: int, signals: QuantSignals, thesis_delta: Any, portfolio_context: Any,
    provisional_output: MicroQuantOutput, news_text: Any,
) -> Tuple[str, Optional[str]]:
    """Phase 4 & 5: the text by the LLM, or the figures alone when it fails."""
    try:
        company_name = signals.company_name or clean_ticker
        search_keyword = f"{clean_ticker} {company_name}".strip()
        vault_text = ports.vault.search_memories(search_keyword)

        sanitized_quant = sanitize_quant_payload_for_llm(signals)
        if thesis_delta:
            sanitized_quant["thesis_delta"] = (
                thesis_delta.model_dump()
                if hasattr(thesis_delta, "model_dump")
                else thesis_delta
            )
        if portfolio_context:
            sanitized_quant["portfolio_context"] = (
                portfolio_context.model_dump()
                if hasattr(portfolio_context, "model_dump")
                else portfolio_context
            )
        cyclical_business = ports.cyclical_business(clean_ticker)
        if cyclical_business:
            sanitized_quant["cyclical_business"] = dict(cyclical_business)
        quant_json = json.dumps(sanitized_quant, ensure_ascii=False)
        narrative_json = json.dumps(
            {
                "ticker": clean_ticker,
                "vault_context": vault_text,
                "news_context": news_text,
            },
            ensure_ascii=False,
        )

        narrative_res = ports.synthesizer.synthesize_narrative(
            quant_json=quant_json,
            narrative_json=narrative_json,
        )

        final_output = provisional_output.model_copy()
        final_output.narrative_analysis = narrative_res.narrative_analysis
        final_output.base_case_summary = narrative_res.base_case_summary
        final_output.text_notes = text_notes(final_output.narrative_analysis, final_output.base_case_summary, sanitized_quant)
        final_output.narrative_status = "available"
        final_output.error_code = None

        if payload.save_to_vault and _is_latest_ticker_revision(clean_ticker, rev_seq):
            ports.vault.write_sidecar(final_output)

        job_repo.append_job_log(
            job_id,
            "equity_narrative",
            "Equity narrative synthesis complete and merged with numeric revision.",
            role="reply",
            label="Equity Narrative Complete",
        )
        return "done", None
    except Exception as exc:
        err_code, err_desc = ports.synthesizer.classify_exception(exc)
        log.warning("Equity narrative synthesis failed [%s]: %s", err_code, exc)

        failed_output = provisional_output.model_copy()
        _leave_without_narrative(failed_output, err_code, getattr(exc, "reasons", ()))

        if payload.save_to_vault and _is_latest_ticker_revision(clean_ticker, rev_seq):
            ports.vault.write_sidecar(failed_output)

        job_repo.append_job_log(
            job_id,
            "equity_narrative",
            f"Narrative synthesis failed [{err_code}]: {err_desc}. Numeric snapshot preserved.",
            role="reply",
            label="Equity Narrative Error",
        )
        return "done_with_warnings", f"Numbers refreshed; narrative unavailable ({err_code})"


def _run_quant(
    clean_ticker: str, market: str, job_repo: JobRepositoryPort, job_id: str, ports: EquityRefreshPorts,
) -> QuantSignals | str:
    """The signals, or the words of what went wrong."""
    job_repo.append_job_log(
        job_id,
        "equity_quant",
        f"Starting deterministic quantitative analysis for {clean_ticker} ({market})...",
        role="instruction",
        label="Equity Quant",
    )

    quant_raw_json = ports.quant.compute_signals(clean_ticker, market)
    if isinstance(quant_raw_json, dict):
        quant_data = quant_raw_json
    else:
        try:
            quant_data = json.loads(quant_raw_json)
        except Exception as exc:
            err_msg = f"Failed to parse quant output JSON: {exc}"
            job_repo.append_job_log(
                job_id, "equity_quant", err_msg, role="reply", label="Quant Parse Error"
            )
            return err_msg

    if quant_data.get("run_status") == "error":
        err_code = quant_data.get("error_code") or "QUANT_EXECUTION_ERROR"
        err_msg = quant_data.get("error_message") or "Quant execution error"
        job_repo.append_job_log(
            job_id,
            "equity_quant",
            f"Quant failed [{err_code}]: {err_msg}",
            role="reply",
            label="Quant Error",
        )
        return f"{err_code}: {err_msg}"

    try:
        signals = QuantSignals.model_validate(quant_data)
    except Exception as exc:
        err_msg = f"Schema validation failed for QuantSignals: {exc}"
        job_repo.append_job_log(
            job_id, "equity_quant", err_msg, role="reply", label="Validation Error"
        )
        return err_msg

    analysis_price_str = (
        f"${signals.atomic_market_snapshot.analysis_price}"
        if signals.atomic_market_snapshot
        else "N/A"
    )
    job_repo.append_job_log(
        job_id,
        "equity_quant",
        f"Quant analysis complete for {clean_ticker}: Price={analysis_price_str}",
        role="reply",
        label="Equity Quant Complete",
    )
    return signals


def execute_equity_refresh_workflow(
    payload: EquityRefreshPayload,
    job_repo: JobRepositoryPort,
    job_id: str,
    *,
    ports: EquityRefreshPorts,
) -> Tuple[str, Optional[str]]:
    """Execute the 5-phase deterministic equity refresh pipeline via injected ports.

    Phases:
    1. equity_quant: Compute deterministic Python quant signals & snapshot.
    2. persist_numeric: Atomically write numeric revision sidecar with narrative_status="pending".
    3. equity_news: Ingest raw news evidence.
    4. equity_narrative: Synthesize LLM narrative if requested & available.
    5. persist_final: Update sidecar with final narrative status & error code (revision-fenced).

    Returns:
        tuple (terminal_status, terminal_error) e.g. ("done", None) or ("done_with_warnings", "...")
    """
    clean_ticker = payload.ticker.strip().upper()
    market = payload.market
    ticker_lock = _get_ticker_lock(clean_ticker)

    with ticker_lock:
        rev_seq = _claim_ticker_revision(clean_ticker)

        # -------------------------------------------------------------
        # Phase 1: equity_quant
        # -------------------------------------------------------------
        signals = _run_quant(clean_ticker, market, job_repo, job_id, ports)
        if isinstance(signals, str):
            return "error", signals

        # -------------------------------------------------------------
        # Phase 2: persist_numeric
        # -------------------------------------------------------------
        provisional_output, run_id, thesis_delta, portfolio_context = _provisional_output(
            ports, clean_ticker, market, signals,
        )
        _publish_numeric(payload, job_repo, job_id, ports, clean_ticker, rev_seq, run_id, provisional_output)

        # -------------------------------------------------------------
        # Phase 3: equity_news
        # -------------------------------------------------------------
        news_text = ports.news.fetch_news(clean_ticker, market)
        if payload.save_to_vault:
            ports.news.persist_news(clean_ticker, news_text)

        if not payload.narrative_requested:
            _leave_without_narrative(provisional_output, None)
            if payload.save_to_vault and _is_latest_ticker_revision(clean_ticker, rev_seq):
                ports.vault.write_sidecar(provisional_output)
            return "done", None

        # -------------------------------------------------------------
        # Phase 4 & 5: equity_narrative & persist_final
        # -------------------------------------------------------------
        is_llm_ready, preflight_msg = ports.synthesizer.check_preflight()
        if not is_llm_ready:
            log.info("LLM preflight failed for narrative generation: %s", preflight_msg)
            _leave_without_narrative(provisional_output, "LLM_UNAVAILABLE")
            if payload.save_to_vault and _is_latest_ticker_revision(clean_ticker, rev_seq):
                ports.vault.write_sidecar(provisional_output)
            job_repo.append_job_log(
                job_id,
                "equity_narrative",
                f"LLM endpoint unavailable: {preflight_msg}. Numeric snapshot preserved.",
                role="reply",
                label="Equity Narrative Unavailable",
            )
            return "done_with_warnings", "Numbers refreshed; narrative unavailable"

        return _write_narrative(
            payload, job_repo, job_id, ports, clean_ticker, rev_seq, signals, thesis_delta, portfolio_context,
            provisional_output, news_text,
        )
