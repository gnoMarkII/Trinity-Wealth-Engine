import json

from langchain_core.language_models.chat_models import BaseChatModel

from core.equity_analytics.narrative_check import NarrativeMismatchError, tidy_text
from core.equity_analytics.reader_notes import told_to_the_writer
from core.logger import get_logger
from core.prompt_harness import get_harness
from schemas.micro_quant_schemas import EquityNarrativeOutput
from tools.market.equity_report_formatter import build_data_quality_flag_labels

log = get_logger(__name__)


def invoke_equity_synthesizer(
    model: BaseChatModel,
    quant_json: str,
    narrative_json: str,
) -> EquityNarrativeOutput:
    """Invoke the model with structured output + retry layer — มิเรอร์ agents/strategic_allocator.py

    LLM เห็นเฉพาะ quant_json/narrative_json ที่ validate ผ่านมาแล้วเป็น read-only context
    เขียนได้แค่ narrative text ตาม EquityNarrativeOutput schema — ไม่มี field ตัวเลขให้แตะเลย

    Raises:
        NarrativeMismatchError: the text still contradicts the figures after one rewrite.
    """
    from validators.structured_output_retry import invoke_with_retry

    try:
        quant_data = json.loads(quant_json) if quant_json else {}
    except ValueError as exc:
        log.warning("equity_synthesizer: failed to parse quant_json for observable registry: %s", exc)
        quant_data = {}
    flag_words = {
        flag: words["label"] for flag, words in build_data_quality_flag_labels(quant_data.get("data_quality_flags") or []).items()
    }
    # The checker compares with the codes; the AI reads words, or it would write the codes.
    sent = json.dumps({**quant_data, "data_quality_flags": list(flag_words.values())}, ensure_ascii=False) if quant_data else quant_json

    harness = get_harness("equity_synthesizer")
    messages = [
        {"role": "system", "content": harness.get_system_prompt()},
        {"role": "human", "content": harness.get_skill_text(
            "HUMAN.md",
            quant_json=sent,
            facts="\n".join(f"- {fact}" for fact in told_to_the_writer(quant_data)) or "- ไม่มี",
            narrative_json=narrative_json,
        )},
    ]

    narrative, quality = invoke_with_retry(
        model=model,
        messages=messages,
        output_schema=EquityNarrativeOutput,
        observable_registry={"quant_data": quant_data},
        max_retries=1,
        agent_name="equity_synthesizer",
    )
    contradictions = getattr(quality, "blocking_issues", None)
    if contradictions:
        raise NarrativeMismatchError(contradictions)
    return narrative.model_copy(update={
        "narrative_analysis": tidy_text(narrative.narrative_analysis, flag_words),
        "base_case_summary": tidy_text(narrative.base_case_summary, flag_words),
    })
