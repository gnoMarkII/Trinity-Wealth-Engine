"""What the tools of Hermes read and do: one function per tool, joined to them by ``connect_tools``."""
from __future__ import annotations

import json
from functools import partial
from typing import Any, Optional

from api.composition.entrance import wiring
from core.logger import get_logger
from core.portfolio.stock_cap import resolve_stock_cap
from fastapi import Request

logger = get_logger(__name__)


def connect_tools(request: Optional[Request], repo: Any, sandbox: Any) -> None:
    """Give every tool of Hermes the function that reads or does what it needs."""
    from tools.hermes_bridge import trinity_mcp_server as tools

    tools.set_research_job_dispatcher(partial(_dispatch_research, request))
    tools.set_macro_provider(_get_macro_data)
    tools.set_portfolio_provider(_get_portfolio_data)
    tools.set_advisory_provider(_get_advisory_data)
    tools.set_opportunity_provider(_get_opportunity_data)
    tools.set_calendar_provider(_get_calendar_data)
    tools.set_digest_provider(_get_digest_data)
    tools.set_equity_report_provider(_get_equity_report_data)
    tools.set_equity_promises_provider(_get_equity_promises_data)
    tools.set_look_through_provider(_get_look_through_data)
    tools.set_fund_performance_provider(_get_fund_performance_data)
    tools.set_fund_compare_provider(_compare_mutual_funds_data)
    tools.set_essence_buckets_provider(_get_essence_buckets_data)
    tools.set_screener_provider(_get_screener_data)
    tools.set_search_vault_provider(_search_vault_data)
    tools.set_save_vault_provider(_save_vault_data)
    tools.set_sandbox_adapter(sandbox)
    tools.set_morning_pm_review_provider(_get_morning_delta_data)
    tools.set_stock_theses_provider(_get_stock_theses_data)
    tools.set_thesis_synthesizer_provider(_synthesize_thesis_data)
    tools.set_batch_thesis_synthesizer_provider(_batch_synthesize_theses_data)
    tools.set_session_search_provider(partial(_search_advisor_sessions_data, repo))
    tools.set_kanban_routine_provider(_get_kanban_routine_data)
    tools.set_subagent_runner_provider(partial(_run_subagents_data, sandbox))


def _resolve_known_ticker(raw: str) -> str:
    from tools.market.ticker_resolver import resolve_equity_ticker

    clean = (raw or "").strip()
    if not clean:
        return ""
    known = None
    try:
        known = wiring().get_equity_query_service().list_latest()
    except Exception:
        known = None
    return resolve_equity_ticker(clean, known_records=known)


def _dispatch_research(request: Optional[Request], ticker: str, research_type: str) -> str:
    clean_ticker = _resolve_known_ticker(ticker)
    r_type = (research_type or "").strip().lower()
    flow_map = {
        "news_youtube": "news_youtube",
        "news_funnel": "news_funnel",
        "notebooklm": "notebooklm",
    }
    flow = flow_map.get(r_type, "manager")
    if clean_ticker:
        instruction = f"วิเคราะห์หุ้น {clean_ticker} แบบละเอียด"
    elif flow == "news_youtube":
        instruction = "ดึงและสรุปข่าวเศรษฐกิจ/YouTube ล่าสุด"
    elif flow == "news_funnel":
        instruction = "คัดกรองข่าวสำคัญเข้า News Funnel"
    elif flow == "notebooklm":
        instruction = "สร้าง Podcast สรุปภาพรวมการลงทุนด้วย NotebookLM"
    else:
        instruction = "วิเคราะห์ภาพรวมเศรษฐกิจมหภาค"

    card_id = None
    kanban_svc = None
    try:
        kanban_svc = wiring().get_kanban_service()
        card, _ = kanban_svc.create_card(
            title=instruction,
            flow=flow,
            prompt=instruction,
            scope="both",
        )
        card_id = getattr(card, "card_id", None)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("Failed to create kanban card during research dispatch: %s", exc)
        card_id = None

    active_queue = None
    if request is not None and hasattr(request.app.state, "job_queue") and request.app.state.job_queue:
        active_queue = request.app.state.job_queue
    elif wiring()._GLOBAL_APP_JOB_QUEUE is not None:
        active_queue = wiring()._GLOBAL_APP_JOB_QUEUE

    approval_meta = {
        "title": instruction,
        "ticker": clean_ticker or None,
        "research_type": r_type or flow,
    }

    if active_queue is not None:
        job_id = active_queue.dispatch(
            instruction=instruction,
            card_id=card_id,
            flow=flow,
            scope="both",
            require_approval=True,
            approval_metadata=approval_meta,
        )
    else:
        from api.jobs import JobQueue, default_run_fn
        q = JobQueue(run_fn=default_run_fn)
        job_id = q.dispatch(
            instruction=instruction,
            card_id=card_id,
            flow=flow,
            scope="both",
            require_approval=True,
            approval_metadata=approval_meta,
        )

    if card_id and kanban_svc:
        try:
            kanban_svc.move_card(card_id, "approval", job_id=job_id)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("Failed to move card %s to approval: %s", card_id, exc)

    return job_id


# The data functions below let failures reach their tool, which logs them and answers "Error: ...".
# A failure must never read as "no risk found" or as an answer made up in its place.
def _get_macro_data() -> str:
    dash = wiring().get_macro_service().dashboard()
    if not dash:
        return "ยังไม่มีบทวิเคราะห์ภาพรวมเศรษฐกิจในระบบ"
    return json.dumps(dash, ensure_ascii=False, indent=2, default=str)


def _get_portfolio_data() -> str:
    svc = wiring().get_portfolio_service()
    state = svc.get_structured_portfolio_state(refresh_prices=False)
    summary = state.summary
    holdings_summary = []
    for h in state.holdings[:12]:
        holdings_summary.append({
            "symbol": h.symbol,
            "asset_type": getattr(h, "asset_type", "equity"),
            "units": float(getattr(h, "units", 0) or 0),
            "current_price_thb": float(getattr(h, "current_price_thb", 0) or 0),
            "current_price_usd": float(getattr(h, "current_price_usd", 0) or 0) if getattr(h, "current_price_usd", None) is not None else None,
            "market_value_thb": float(getattr(h, "market_value_thb", 0) or 0),
            "unrealized_pnl_pct": float(getattr(h, "unrealized_pnl_percent", 0) or 0) if getattr(h, "unrealized_pnl_percent", None) is not None else None,
            "bucket_id": getattr(h, "bucket_id", None),
        })
    return json.dumps({
        "currency": "THB",
        "total_value_thb": float(summary.total_value_thb) if summary else 0.0,
        "total_cost_basis_thb": float(summary.total_cost_basis_thb) if summary else 0.0,
        "unrealized_profit_thb": float(summary.total_unrealized_profit) if summary else 0.0,
        "realized_profit_ytd_thb": float(summary.total_realized_profit_ytd) if summary else 0.0,
        "top_holdings": holdings_summary,
        "holdings_count": len(state.holdings),
    }, ensure_ascii=False, indent=2)


def _fund_data_gaps() -> list[str]:
    """What is not known about the stocks inside the funds, in words Hermes can pass on."""
    try:
        coverage = wiring().get_fund_look_through_service().get_portfolio_look_through(portfolio_id="default").coverage
        if coverage is None:
            raise RuntimeError("no coverage")
    except Exception as exc:
        logger.warning("Could not look through the funds: %s", exc)
        return ["อ่านหุ้นในกองทุนไม่สำเร็จ จึงยังบอกไม่ได้ว่าหุ้นหรือ sector ใดกระจุกตัวเมื่อรวมกองทุน"]
    if coverage.total_fund_value_thb <= 0:
        return []
    gaps = []
    if coverage.fund_fetch_coverage < 100:
        gaps.append(f"อ่านข้อมูลกองทุนได้ {coverage.fund_fetch_coverage:.0f}% ของเงินในกองทุน ความเสี่ยงกระจุกตัวอาจสูงกว่าที่เห็น")
    if coverage.security_look_through_coverage < 100:
        gaps.append(f"กองทุนเปิดเผยหุ้นที่ถือราว {coverage.security_look_through_coverage:.0f}% ของเงินในกองทุน ยอดจริงของหุ้นแต่ละตัวอาจสูงกว่านี้")
    return gaps


def _get_advisory_data() -> str:
    adv_dto = wiring().get_portfolio_advisory_service().get_portfolio_advisory(portfolio_id="default")
    if not adv_dto:
        raise RuntimeError("portfolio advisory returned no result")
    from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory

    # The advisory goes on without data it cannot read, so what was missing is added here.
    data_gaps = _fund_data_gaps()
    try:
        axis = wiring().ConfirmedPolicyAdapter(uow_factory=SqliteInvestorRuntimeUowFactory()).read_investment_axis("default")
    except Exception as exc:
        logger.warning("Could not read the investor's rules for the advisory answer: %s", exc)
        axis = None
        data_gaps.append("อ่านหลักลงทุนของผู้ใช้ไม่สำเร็จ แผนนี้จึงใช้เพดานหุ้นเดียวค่าเริ่มต้นของระบบ")
    stock_cap = resolve_stock_cap(axis)
    return json.dumps({
        "advisory_status": "active",
        "portfolio_id": "default",
        "evaluated_at": adv_dto.evaluated_at,
        "total_nav_thb": adv_dto.total_nav_thb,
        "cash_plan": adv_dto.cash_plan.model_dump() if adv_dto.cash_plan else None,
        "risk_radar": adv_dto.risk_radar.model_dump() if adv_dto.risk_radar else None,
        "holdings_count": len(adv_dto.holdings_advisory),
        "single_stock_cap_pct": stock_cap.pct,
        "cap_is_investors_own": stock_cap.is_investors_own,
        "anomalies_count": len(adv_dto.anomaly_warnings),
        "anomalies": [f"{w.ticker}: {w.message}" for w in adv_dto.anomaly_warnings],
        "holdings_left_out": [f"{q.symbol}: {q.reason}" for q in adv_dto.quarantined_holdings],
        "data_gaps": data_gaps,
    }, ensure_ascii=False, indent=2, default=str)


def _get_opportunity_data() -> str:
    found = wiring().get_portfolio_opportunity_service().get_opportunities(portfolio_id="default")
    gaps = [*found.missing_requirements, *found.warnings]
    if not found.candidates and found.snapshot_meta.get("look_through_coverage_pct", 0) < 100:
        return f"Error: ยังหาหุ้นไม่ได้ เพราะข้อมูลไม่ครบ ({'; '.join(gaps)})"
    if not found.candidates:
        return "ไม่มีหุ้นในกองทุนของพอร์ต และยังไม่มีหุ้นที่เคยวิเคราะห์"
    answer = {
        "stocks": [
            {
                "symbol": c.candidate.symbol,
                "company_name": c.candidate.company_name,
                "composite_score": c.composite_score,
                "valuation_upside_pct": c.valuation_upside_pct,
                "valuation_method": c.target_price_basis,
                "is_actionable": c.is_actionable,
            }
            for c in found.candidates[:5]
        ],
        "total_found": len(found.candidates),
        "warnings": gaps,
    }
    return json.dumps(answer, ensure_ascii=False, indent=2, default=str)


def _get_calendar_data() -> str:
    stocks = wiring().get_portfolio_calendar_service().get_calendar(portfolio_id="default")
    economy = wiring().get_economic_calendar_service().get_calendar()
    return json.dumps(
        {
            "economic_events_next_60_days": [e for e in economy["events"] if 0 <= e["days_until"] <= 60],
            "economic_sources_not_up_to_date": [s for s in economy["sources"] if s["status"] != "current"],
            "stock_events": [e for e in stocks["events"] if e["days_until"] >= 0],
            "stocks_not_read": stocks["tickers_failed"],
        },
        ensure_ascii=False, indent=2, default=str,
    )


def _get_digest_data() -> str:
    res = wiring().get_digest_service().get_daily_digest()
    if res.get("has_digest") and res.get("digest"):
        return json.dumps(res["digest"], ensure_ascii=False, indent=2, default=str)
    return "ยังไม่มีสรุป Daily Digest สำหรับวันนี้"


def _get_equity_report_data(ticker: str) -> str:
    from schemas.micro_quant_schemas import QuantSignals
    from tools.hermes_bridge.equity_summary import summarize_signals

    resolved = _resolve_known_ticker(ticker)
    candidates = [resolved] if resolved else []
    raw_upper = (ticker or "").strip().upper()
    if raw_upper and raw_upper not in candidates:
        candidates.append(raw_upper)

    eq_svc = wiring().get_equity_query_service()
    for cand in candidates:
        detail = eq_svc.get_detail(cand)
        if detail and isinstance(detail, dict):
            payload: dict[str, Any] = {
                "ticker": detail.get("ticker", cand),
                "company_name": detail.get("company_name", cand),
                "analysis_date": detail.get("analysis_date"),
                "evaluated_at": detail.get("evaluated_at"),
                "composite_score": detail.get("composite_score"),
                "market_sentiment": detail.get("market_sentiment"),
                "base_case_summary": detail.get("base_case_summary"),
                "narrative_analysis": detail.get("narrative_analysis"),
                "thesis_delta": detail.get("thesis_delta"),
            }
            payload["quant_signals_summary"] = summarize_signals(QuantSignals.model_validate(detail["quant_signals"]))
            payload["quant_signals"] = detail["quant_signals"]
            return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    target_label = resolved or raw_upper or ticker
    return f"ไม่พบบทวิเคราะห์ของหุ้น {target_label} ในฐานข้อมูล"


def _get_equity_promises_data(ticker: str) -> str:
    import dataclasses

    def read_promises() -> Any:
        ledger = wiring().get_promise_service().get_ledger(resolved)
        return ledger.model_dump() if ledger else None

    def read_review() -> Any:
        review = wiring().get_position_review_service().run_position_review(resolved)
        return dataclasses.asdict(review) if review else None

    resolved = _resolve_known_ticker(ticker) or ticker.strip().upper()
    found: dict[str, Any] = {}
    failed: dict[str, str] = {}
    for part, read in (("promise_scores", read_promises), ("position_review", read_review)):
        try:
            if (value := read()) is not None:
                found[part] = value
        except Exception as exc:
            logger.warning("Could not read %s of %s: %s", part, resolved, exc)
            failed[part] = str(exc)
    if not found and failed:
        raise RuntimeError("; ".join(f"{part}: {reason}" for part, reason in failed.items()))
    if not found:
        return f"ไม่พบข้อมูลคำสัญญาของผู้บริหารหรือ Thesis ของหุ้น {resolved} ในระบบ จึงยังบอกไม่ได้ว่ามีสัญญาณผิดสัญญาหรือไม่"
    answer = {"ticker": resolved, **found}
    if failed:
        answer["could_not_read"] = failed
    return json.dumps(answer, ensure_ascii=False, indent=2, default=str)


def _get_look_through_data() -> str:
    dto = wiring().get_fund_look_through_service().get_portfolio_look_through_dto(portfolio_id="default")
    if not dto:
        raise RuntimeError("fund look-through returned no result")
    return json.dumps({**dto.model_dump(), "data_gaps": _fund_data_gaps()}, ensure_ascii=False, indent=2, default=str)


def _get_fund_performance_data(symbol: str, timeframe: str = "3Y") -> str:
    from application.portfolio.fund_performance_ports import (
        FundDataUnavailableError,
        FundNotFoundError,
    )
    tf = str(timeframe or "3Y").upper()
    if tf not in ("3M", "6M", "YTD", "1Y", "3Y", "5Y", "MAX"):
        tf = "3Y"
    try:
        perf_svc = wiring().get_fund_performance_service()
        dto = perf_svc.get_fund_performance_dto(
            symbol=symbol,
            timeframe=tf,  # type: ignore[arg-type]
            portfolio_id="default",
        )
        payload = dto.model_dump(exclude={"nav_series"})
        return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    except (FundNotFoundError, FundDataUnavailableError) as exc:
        return f"Error: {exc}"
    except Exception as exc:
        return f"Error: ไม่สามารถดึงผลตอบแทนกองทุน '{symbol}' ได้ ({exc})"


def _compare_mutual_funds_data(symbols: list[str], timeframe: str = "3Y") -> str:
    from application.portfolio.fund_performance_ports import (
        FundCompareValidationError,
        FundDataUnavailableError,
        FundNotFoundError,
    )
    tf = str(timeframe or "3Y").upper()
    if tf not in ("3M", "6M", "YTD", "1Y", "3Y", "5Y", "MAX"):
        tf = "3Y"
    try:
        perf_svc = wiring().get_fund_performance_service()
        dto = perf_svc.compare_funds_dto(
            symbols=symbols,
            timeframe=tf,  # type: ignore[arg-type]
            portfolio_id="default",
        )
        payload = dto.model_dump(exclude={"normalized_series"})
        return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    except (FundCompareValidationError, FundNotFoundError, FundDataUnavailableError) as exc:
        return f"Error: {exc}"
    except Exception as exc:
        return f"Error: ไม่สามารถเปรียบเทียบกองทุนได้ ({exc})"


def _get_essence_buckets_data() -> str:
    from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory

    policy = wiring().ConfirmedPolicyAdapter(uow_factory=SqliteInvestorRuntimeUowFactory())
    axis = policy.read_investment_axis("default")
    buckets = policy.read_bucket_policy("default")
    bucket_alloc, _ = wiring().get_portfolio_service().get_structured_bucket_allocation(portfolio_id="default")
    answer = {
        "confirmed_axis": axis,
        "bucket_policy": buckets,
        "current_bucket_allocation": bucket_alloc,
    }
    if not axis:
        answer["note"] = "ผู้ใช้ยังไม่ได้ยืนยันหลักลงทุน"
    return json.dumps(answer, ensure_ascii=False, indent=2, default=str)


def _get_screener_data(tickers: list[str]) -> str:
    eq_svc = wiring().get_equity_query_service()
    resolved_tickers = [_resolve_known_ticker(t) or t for t in tickers[:8]]
    results = []
    missing = []
    for t in resolved_tickers:
        det = eq_svc.get_detail(t)
        if not isinstance(det, dict) or not det:
            missing.append(t)
            continue
        results.append({
            "ticker": det.get("ticker", t),
            "company_name": det.get("company_name", t),
            "composite_score": det.get("composite_score"),
            "market_sentiment": det.get("market_sentiment"),
            "quant_signals": det.get("quant_signals"),
        })
    if not results:
        return f"ยังเปรียบเทียบไม่ได้ เพราะไม่มีบทวิเคราะห์ของ {', '.join(missing)} ในระบบ"
    return json.dumps({"stocks": results, "not_analyzed": missing}, ensure_ascii=False, indent=2, default=str)


def _search_vault_data(query: str) -> str:
    from tools.archivist.search import search_all_memories

    return str(search_all_memories.invoke({"keyword": query}))


def _save_vault_data(title: str, content: str) -> str:
    try:
        from tools.archivist.writer import save_memory
        res = save_memory.invoke({
            "title": title,
            "content": content,
            "folder_path": "30_Knowledge_Base/Advisor_Notes",
            "tags": ["advisor", "insight"],
            "entity_type": "advisor_note",
        })
        return f"บันทึกลงใน Vault เรียบร้อยแล้ว: {res}"
    except Exception as exc:
        return f"ไม่สามารถบันทึกลง Vault ได้: {exc}"


def _get_morning_delta_data() -> str:
    try:
        svc = wiring().get_pm_review_service()
        packet = svc.build_morning_packet()
        return json.dumps(packet.to_dict(), ensure_ascii=False, indent=2, default=str)
    except Exception as exc:
        return f"ไม่สามารถดึงข้อมูล Morning Delta ได้: {exc}"


def _get_stock_theses_data(ticker: str = "") -> str:
    try:
        svc = wiring().get_thesis_service()
        clean = _resolve_known_ticker(ticker) if ticker.strip() else ""
        if clean:
            t = svc.get_active_thesis(clean)
            if t:
                return json.dumps(t.to_dict(), ensure_ascii=False, indent=2, default=str)
            return f"ไม่พบ Thesis สำหรับหุ้น {clean}"
        theses = svc.list_active_theses()
        return json.dumps([t.to_dict() for t in theses], ensure_ascii=False, indent=2, default=str)
    except Exception as exc:
        return f"ไม่สามารถดึงข้อมูล Theses ได้: {exc}"


def _synthesize_thesis_data(ticker: str, dry_run: bool = False) -> str:
    try:
        synth = wiring().get_thesis_synthesis_service()
        res = synth.synthesize_thesis_for_ticker(ticker=ticker, dry_run=dry_run)
        return json.dumps(res, ensure_ascii=False, indent=2, default=str)
    except Exception as exc:
        return f"ไม่สามารถสังเคราะห์ Thesis ได้: {exc}"


def _batch_synthesize_theses_data(portfolio_id: str = "default", dry_run: bool = False) -> str:
    try:
        synth = wiring().get_thesis_synthesis_service()
        res = synth.batch_synthesize_portfolio_theses(portfolio_id=portfolio_id, dry_run=dry_run)
        return json.dumps(res, ensure_ascii=False, indent=2, default=str)
    except Exception as exc:
        return f"ไม่สามารถรัน Batch สังเคราะห์ Theses ได้: {exc}"


def _search_advisor_sessions_data(
    repo: Any, query: str, limit: int = 6, exclude_session_id: Optional[str] = None
) -> str:
    try:
        hits = repo.search_messages(
            query=query, limit=limit, exclude_session_id=exclude_session_id
        )
        if not hits:
            return f"ไม่พบบทสนทนาในอดีตที่เกี่ยวข้องกับ '{query}'"
        return json.dumps(hits, ensure_ascii=False, indent=2, default=str)
    except Exception as exc:
        return f"ไม่สามารถค้นหาประวัติการสนทนาได้: {exc}"


def _get_kanban_routine_data(filter_mode: str = "all") -> str:
    mode = (filter_mode or "all").strip().lower()
    payload: dict[str, Any] = {}
    try:
        if mode in ("all", "kanban"):
            cards = wiring().get_kanban_service().list_cards()
            payload["kanban_cards"] = [
                {
                    "id": c.card_id,
                    "title": c.title,
                    "column": getattr(c, "column_name", getattr(c, "column", "")),
                    "ticker": getattr(c, "ticker", ""),
                    "job_type": getattr(c, "job_type", ""),
                    "updated_at": str(getattr(c, "updated_at", "")),
                }
                for c in cards[:30]
            ]
        if mode in ("all", "routines"):
            routines = wiring().get_routine_monitor_service().list_all_routine_records()
            payload["routines"] = [
                r.to_dict() if hasattr(r, "to_dict") else vars(r)
                for r in routines[:25]
            ]
        if mode in ("all", "catalysts"):
            exceptions = wiring().get_catalyst_service().scan_exceptions()
            payload["catalyst_exceptions"] = [
                e.to_dict() if hasattr(e, "to_dict") else vars(e)
                for e in exceptions[:20]
            ]
        return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    except Exception as exc:
        return f"ไม่สามารถดึงข้อมูล Kanban/Routines ได้: {exc}"


def _run_subagents_data(sandbox: Any, tasks: list[dict[str, str]], read_only_tools: list[Any]) -> str:
    from tools.hermes_bridge.gemini_stream_engine import run_readonly_subagents_sync

    aux_model = sandbox.get_config().default_model
    return run_readonly_subagents_sync(tasks, read_only_tools, model_name=aux_model)
