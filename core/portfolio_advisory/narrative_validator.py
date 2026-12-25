"""Post-LLM Narrative Consistency Validator (Guardrail I6).

Architecture Layer: core/portfolio_advisory/ (Pure Domain)
Enforces:
- Detects hallucinated tickers not present in the portfolio or valid universe.
- Detects directional contradictions (e.g. recommending to buy a stock flagged for URGENT_REDUCE).
"""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Any, Iterable, List, Set, Tuple

from core.news_digest.entity_matcher import (
    COMMON_STOPWORDS_AND_ACRONYMS,
    contains_ticker_boundary,
)
from core.portfolio_advisory.models import (
    AdvisoryActionCode,
    PortfolioAdvisoryQuantReport,
)
from core.portfolio.sector_taxonomy import industries_named
from core.portfolio.security_identity import bare_symbol, with_thai_suffix
from core.portfolio_advisory.narrative_text import NUMBER, is_near, names_holding, numbers_in

# Common financial acronyms and macro tickers allowed in narratives
ALLOWED_ACRONYMS: Set[str] = COMMON_STOPWORDS_AND_ACRONYMS

BUY_KEYWORDS = ("ซื้อ", "สะสม", "เพิ่มน้ำหนัก", "buy", "accumulate", "add")
SELL_KEYWORDS = ("ขาย", "ลดน้ำหนัก", "ตัดขาดทุน", "sell", "trim", "cut loss", "reduce")

_TICKER_CANDIDATE_RE = re.compile(r'(?<![A-Za-z0-9])[A-Z]{2,5}(?![A-Za-z0-9])')


_ACTION_CODE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(code.value for code in AdvisoryActionCode) + r")(?![A-Za-z0-9_])")


def _wrong_action_labels(lines: Iterable[str], quant_report: PortfolioAdvisoryQuantReport) -> List[str]:
    """Lines that give a holding another action code than the plan's own.

    Only a line with one code is judged, by the first holding it names: later names are often comparisons.
    """
    actions = {}
    for h in quant_report.holdings_advisory:
        actions[bare_symbol(h.symbol)] = actions[h.symbol.strip().upper()] = h.action_code
    if not actions:
        return []
    names = "|".join(re.escape(name) for name in sorted(actions, key=len, reverse=True))
    holding_re = re.compile(rf"(?<![A-Za-z0-9])(?:{names})(?![A-Za-z0-9])")
    errors = []
    for line in lines:
        codes = set(_ACTION_CODE_RE.findall(line))
        holding = holding_re.search(_ACTION_CODE_RE.sub(" ", line))
        if len(codes) != 1 or not holding:
            continue
        code, action = codes.pop(), actions[holding.group()].value
        if code != action:
            errors.append(f"Wrong Action Label on {holding.group()}: narrative says {code}, but the action code is {action}")
    return errors


_CASH_CLAIM_RE = re.compile(
    r"เงินสด(?:รวม|คงเหลือ|ที่เหลือ|ที่มี|พร้อมใช้งาน|พร้อมใช้|ในมือ)+(?:อยู่|จำนวน|ประมาณ|ราว|ที่|[\s:(])*"
    r"([$฿]?)\s*(\d[\d,]*(?:\.\d+)?)\s*(USD|ดอลลาร์|THB|บาท)?",
    re.IGNORECASE,
)


def _overstated_cash(text: str, quant_report: PortfolioAdvisoryQuantReport) -> List[str]:
    """Amounts called cash at hand that are more than the portfolio's whole cash."""
    plan = getattr(quant_report, "cash_plan", None)
    if plan is None:
        return []
    fx = plan.usd_thb_fx_rate
    total_thb = plan.cash_thb_available + (plan.cash_usd_available * fx if fx else Decimal("0"))
    total_usd = total_thb / fx if fx else plan.cash_usd_available
    errors = []
    for sign, amount, word in _CASH_CLAIM_RE.findall(text):
        unit = word or sign
        if not unit:
            continue
        most = total_usd if unit.upper() in ("USD", "ดอลลาร์", "$") else total_thb
        if Decimal(amount.replace(",", "")) > most * Decimal("1.01") + Decimal("1"):
            errors.append(f"Cash Overstated: '{amount} {unit}' is called available cash, but the portfolio has {most:,.2f}.")
    return errors


def _without_fund_names(text: str, symbols: Iterable[str]) -> str:
    """Drop known names such as "SCBS&P500E", whose parts ("SCBS") would look like unknown tickers."""
    for symbol in sorted((s for s in symbols if s and not s.isalnum()), key=len, reverse=True):
        text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(symbol)}(?![A-Za-z0-9])", " ", text, flags=re.IGNORECASE)
    return text


_SENTENCE_END_RE = re.compile(r"[\n\r]+|[;•\t]+|\.\s+")
_TOO_MUCH_RE = re.compile(r"(?:สูง|มาก)เกินไป|กระจุกตัว(?:อยู่)?(?:ใน)?(?:ระดับ)?(?:ที่)?\s*(?:สูง|มาก)|over-?concentrated|overcrowded", re.IGNORECASE)
_ABOUT_PRICE_RE = re.compile(r"valuation|P/E|ราคา|แพง|มูลค่าหุ้น", re.IGNORECASE)


def _overstated_industries(blocks: Iterable[str], quant_report: PortfolioAdvisoryQuantReport) -> List[str]:
    """Sentences that call an industry too large although it is below the plan's warning level."""
    crowded = set(getattr(getattr(quant_report, "risk_radar", None), "sector_crowding", None) or {})
    errors = []
    for sentence in (s for block in blocks for s in _SENTENCE_END_RE.split(block)):
        claims = [m for m in _TOO_MUCH_RE.finditer(sentence) if "ไม่" not in sentence[max(0, m.start() - 15):m.start()]]
        if not claims or _ABOUT_PRICE_RE.search(sentence):
            continue
        named = industries_named(sentence)
        if named and not named & crowded:
            errors.append(
                f"Industry Overstated: {', '.join(sorted(named))} is called too large, but it is not above the 30% warning level "
                "(see sector_crowding). State its weight without calling it too large."
            )
    return errors


_ORDER_NUMBER_RE = re.compile(rf"[$฿]\s*({NUMBER})|({NUMBER})\s*(?:บาท|THB|USD|ดอลลาร์|หุ้น|หน่วย|ออนซ์)", re.IGNORECASE)
_WEIGHT_CUT_RE = re.compile(rf"(?:สัดส่วน|น้ำหนัก)ลง\s*(?:อีก|ราว|ประมาณ)?\s*({NUMBER})\s*%")


def _wrong_order_numbers(lines: Iterable[str], quant_report: PortfolioAdvisoryQuantReport) -> List[str]:
    """Amounts, units and weight cuts in lines about holdings that the plan's data does not hold."""
    plan = getattr(quant_report, "cash_plan", None)
    cash = [v for v in vars(plan).values() if isinstance(v, Decimal)] if plan is not None else []
    errors = []
    for line in lines:
        named = [h for h in quant_report.holdings_advisory if names_holding(line, h.symbol)]
        if not named:
            continue
        lots = [h.lot_sizing for h in named if h.lot_sizing]
        known = [*cash, sum((lot.amount_thb for lot in lots), Decimal("0"))]
        cuts: List[Decimal] = []
        for h in named:
            from_rationale = numbers_in(h.action_rationale)
            known += [h.current_units, h.current_price_native, h.current_value_thb, *from_rationale]
            known += [v for v in (h.conditional_buy_zone_min, h.conditional_buy_zone_max) if v is not None]
            cuts += [abs(h.weight_drift_pct), *from_rationale]
        for lot in lots:
            known += [Decimal(str(v)) for v in vars(lot).values() if isinstance(v, (int, Decimal))]
        text = _without_fund_names(line, [h.symbol for h in quant_report.holdings_advisory])
        written = [a or b for a, b in _ORDER_NUMBER_RE.findall(text)]
        wrong = [n for n in written if not is_near(Decimal(n.replace(",", "")), known)]
        wrong += [f"{n}%" for n in _WEIGHT_CUT_RE.findall(text) if not is_near(Decimal(n.replace(",", "")), cuts)]
        if wrong:
            symbols = ", ".join(h.symbol for h in named)
            errors.append(f"Wrong Order Number on {symbols}: {', '.join(wrong)} is not in the plan's data. Copy amounts from recommended_lots.")
    return errors


def validate_advisory_narrative_consistency(
    narrative: Any,
    quant_report: PortfolioAdvisoryQuantReport,
) -> Tuple[bool, List[str]]:
    """Validates strategic narrative output against deterministic quant report."""
    errors: list[str] = []

    # 1. Collect all narrative text blocks
    text_blocks: list[str] = []
    if isinstance(narrative, dict):
        text_blocks.append(str(narrative.get("macro_executive_summary") or ""))
        text_blocks.extend(str(s) for s in narrative.get("immediate_action_playbook", []))
        text_blocks.extend(str(s) for s in narrative.get("conditional_dip_plan", []))
        text_blocks.extend(str(s) for s in narrative.get("risk_mitigation_and_hedging", []))
        text_blocks.extend(str(s) for s in narrative.get("whats_working", []))
        text_blocks.extend(str(s) for s in narrative.get("what_concerns_me", []))
        text_blocks.extend(str(s) for s in narrative.get("strategic_discussion_points", []))
    else:
        text_blocks.append(str(getattr(narrative, "macro_executive_summary", "") or ""))
        text_blocks.extend(str(s) for s in getattr(narrative, "immediate_action_playbook", []) or [])
        text_blocks.extend(str(s) for s in getattr(narrative, "conditional_dip_plan", []) or [])
        text_blocks.extend(str(s) for s in getattr(narrative, "risk_mitigation_and_hedging", []) or [])
        text_blocks.extend(str(s) for s in getattr(narrative, "whats_working", []) or [])
        text_blocks.extend(str(s) for s in getattr(narrative, "what_concerns_me", []) or [])
        text_blocks.extend(str(s) for s in getattr(narrative, "strategic_discussion_points", []) or [])

    full_narrative_text = " ".join(text_blocks)

    # 2. Build holding symbol and action map
    valid_symbols: dict[str, AdvisoryActionCode] = {}
    for h in quant_report.holdings_advisory:
        clean = bare_symbol(h.symbol)
        valid_symbols[clean] = h.action_code
        valid_symbols[h.symbol.strip().upper()] = h.action_code
        if getattr(h, "asset_name", None):
            for token in _TICKER_CANDIDATE_RE.findall(h.asset_name):
                valid_symbols[token] = h.action_code

    for q in quant_report.quarantined_holdings:
        clean = bare_symbol(q.symbol)
        valid_symbols[clean] = AdvisoryActionCode.QUARANTINED_DATA_ANOMALY
        valid_symbols[q.symbol.strip().upper()] = AdvisoryActionCode.QUARANTINED_DATA_ANOMALY

    if quant_report.macro_regime_summary:
        macro_str = str(quant_report.macro_regime_summary)
        for token in _TICKER_CANDIDATE_RE.findall(macro_str):
            valid_symbols.setdefault(token, AdvisoryActionCode.HOLD_WITHIN_BAND)

    lt_summary = getattr(quant_report, "look_through_summary", None)
    if lt_summary:
        raw_items = []
        for attr in ("top_overlapped_stocks", "holdings_exposure", "top_holdings"):
            val = getattr(lt_summary, attr, None) or (lt_summary.get(attr) if isinstance(lt_summary, dict) else None)
            if val and isinstance(val, (list, tuple)):
                raw_items.extend(val)

        for item in raw_items:
            raw_sym = (
                getattr(item, "ticker", None)
                or getattr(item, "stock_symbol", None)
                or getattr(item, "symbol", None)
                or (
                    item.get("ticker")
                    or item.get("stock_symbol")
                    or item.get("symbol")
                    if isinstance(item, dict)
                    else None
                )
            )
            if raw_sym:
                sym_clean = bare_symbol(str(raw_sym))
                valid_symbols.setdefault(sym_clean, AdvisoryActionCode.HOLD_WITHIN_BAND)
                valid_symbols.setdefault(str(raw_sym).strip().upper(), AdvisoryActionCode.HOLD_WITHIN_BAND)

    # 3. Directional Contradiction Check
    immediate_text = " ".join(
        narrative.get("immediate_action_playbook", [])
        if isinstance(narrative, dict)
        else getattr(narrative, "immediate_action_playbook", [])
    )

    # Split sentences by newline, bullet point, semicolon, or period with trailing space (Thai-friendly)
    immediate_sentences = [
        s.strip() for s in _SENTENCE_END_RE.split(immediate_text) if s.strip()
    ]

    for sym, action in valid_symbols.items():
        if contains_ticker_boundary(immediate_text, sym):
            # If stock is URGENT_REDUCE, TRIM_OVERWEIGHT, or QUARANTINED, verify it's not advised to buy
            if action in (
                AdvisoryActionCode.URGENT_REDUCE,
                AdvisoryActionCode.TRIM_OVERWEIGHT,
                AdvisoryActionCode.QUARANTINED_DATA_ANOMALY,
                AdvisoryActionCode.WAIT_PRICE_REFRESH,
            ):
                sentences = [s for s in immediate_sentences if contains_ticker_boundary(s, sym)]
                for s in sentences:
                    s_lower = s.lower()
                    if any(bk in s_lower for bk in BUY_KEYWORDS) and not any(sk in s_lower for sk in SELL_KEYWORDS):
                        errors.append(
                            f"Directional Contradiction on {sym}: Action code is {action.value}, but narrative advises buying ('{s.strip()}')"
                        )

            # If stock is ACCUMULATE_NOW or BREAKOUT_BUY, verify it's not advised to panic sell
            elif action in (AdvisoryActionCode.ACCUMULATE_NOW, AdvisoryActionCode.BREAKOUT_BUY):
                sentences = [s for s in immediate_sentences if contains_ticker_boundary(s, sym)]
                for s in sentences:
                    s_lower = s.lower()
                    if any(sk in s_lower for sk in SELL_KEYWORDS) and not any(bk in s_lower for bk in BUY_KEYWORDS):
                        errors.append(
                            f"Directional Contradiction on {sym}: Action code is {action.value}, but narrative advises selling ('{s.strip()}')"
                        )

    # 4. Ticker Hallucination Check
    # Match standalone uppercase ticker candidates (2 to 5 uppercase characters)
    raw_candidates = set(_TICKER_CANDIDATE_RE.findall(_without_fund_names(_ACTION_CODE_RE.sub(" ", full_narrative_text), valid_symbols)))
    for cand in raw_candidates:
        if cand in ALLOWED_ACRONYMS:
            continue
        if cand not in valid_symbols and with_thai_suffix(cand) not in valid_symbols:
            # Check if mentioned in macro regime or focus themes
            if quant_report.macro_regime_summary:
                macro_str = str(quant_report.macro_regime_summary)
                if cand in macro_str:
                    continue
            errors.append(f"Hallucinated Ticker Detected: '{cand}' is not an active portfolio holding or valid reference.")

    # 5. Order amounts must not be presented as cash at hand
    errors.extend(_overstated_cash(full_narrative_text, quant_report))

    # 6. A holding keeps the action code the plan gave it
    errors.extend(_wrong_action_labels(text_blocks, quant_report))

    # 7. Industries below the warning level are not "too large"
    errors.extend(_overstated_industries(text_blocks, quant_report))

    # 8. Orders carry the plan's own amounts
    orders = narrative if isinstance(narrative, dict) else vars(narrative)
    errors.extend(_wrong_order_numbers(
        [str(s) for key in ("immediate_action_playbook", "conditional_dip_plan") for s in orders.get(key) or []], quant_report
    ))

    is_valid = len(errors) == 0
    return is_valid, errors
