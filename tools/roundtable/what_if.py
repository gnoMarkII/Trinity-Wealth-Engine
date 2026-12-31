"""A "what if" question about one holding: read the numbers out of it, then write the Decimal script that works them out."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import re
from typing import Any, List, Optional, Sequence, Set, Tuple

_ALLOCATION_CUE_RE = re.compile(
    r"(?i)(?:\btarget\s+allocation\b|\ballocation\b|\ballocate\b|"
    r"\bportfolio\s+(?:weight|allocation)\b|\btarget\s+weight\b|\bweight\s+target\b|"
    r"\u0e2a\u0e31\u0e14\u0e2a\u0e48\u0e27\u0e19|\u0e08\u0e31\u0e14\u0e2a\u0e23\u0e23|"
    r"\u0e19\u0e49\u0e33\u0e2b\u0e19\u0e31\u0e01|\u0e40\u0e1b\u0e49\u0e32\u0e2b\u0e21\u0e32\u0e22)"
)
_PRICE_DROP_CUE_RE = re.compile(
    r"(?i)(?:\bprice\s*(?:drops?|declines?|falls?|down)\b|"
    r"\b(?:drop(?:s|ped)?|declin(?:e|es|ed)|fall(?:s|en)?|down)\s*(?:by\s*)?\d*\s*%?\s*(?:in\s+)?price\b|"
    r"\u0e23\u0e32\u0e04\u0e32(?:\u0e2b\u0e38\u0e49\u0e19)?\s*(?:\u0e25\u0e07|\u0e25\u0e14(?:\u0e25\u0e07)?|\u0e1b\u0e23\u0e31\u0e1a\u0e25\u0e07)|"
    r"\u0e1b\u0e23\u0e31\u0e1a\u0e23\u0e32\u0e04\u0e32\s*(?:\u0e25\u0e07|\u0e25\u0e14(?:\u0e25\u0e07)?)|"
    r"(?:\u0e25\u0e14\u0e25\u0e07|\u0e1b\u0e23\u0e31\u0e1a\u0e25\u0e07))"
)
_SHARE_ACTION_RE = re.compile(
    r"(?i)(?:\b(?:buy|purchase|add|invest|accumulate)\b|"
    r"\u0e0b\u0e37\u0e49\u0e2d|\u0e25\u0e07\u0e17\u0e38\u0e19|\u0e40\u0e1e\u0e34\u0e48\u0e21)"
)
_NEGATIVE_ACTION_RE = re.compile(
    r"(?i)(?:\b(?:not|never|don't|do not|wouldn't|won't|shouldn't|can't|cannot)\s+"
    r"(?:(?:want|plan|intend)\s+to|to)?\s*(?:buy|purchase|add|invest|accumulate)\b|"
    r"(?:\u0e44\u0e21\u0e48\s*(?:\u0e04\u0e27\u0e23\s*)?|"
    r"\u0e2b\u0e49\u0e32\u0e21\s*|\u0e2d\u0e22\u0e48\u0e32\s*)"
    r"(?:buy|purchase|add|invest|accumulate|\u0e0b\u0e37\u0e49\u0e2d|\u0e25\u0e07\u0e17\u0e38\u0e19|\u0e40\u0e1e\u0e34\u0e48\u0e21))"
)
_SELL_ACTION_RE = re.compile(
    r"(?i)(?:\b(?:sell|sale|reduce|trim|exit)\b|"
    r"\u0e02\u0e32\u0e22|\u0e25\u0e14\u0e2b\u0e38\u0e49\u0e19|\u0e25\u0e14\u0e1e\u0e2d\u0e23\u0e4c|\u0e15\u0e31\u0e14\u0e02\u0e32\u0e22)"
)
_HELD_ACTION_RE = re.compile(
    r"(?i)(?:\b(?:hold|holds|holding|own|owns|have)\b|\u0e16\u0e37\u0e2d|\u0e04\u0e23\u0e2d\u0e1a\u0e04\u0e23\u0e2d\u0e07)"
)
_TRANSACTION_CLAUSE_BOUNDARY_RE = re.compile(
    r"(?i)[.!?;\n]+|\b(?:but|however|although|or)\b|\u0e41\u0e25\u0e49\u0e27|\u0e41\u0e15\u0e48|\u0e2b\u0e23\u0e37\u0e2d"
)
_BUDGET_CONTEXT_RE = re.compile(
    r"(?i)(?:\bbuy\b|\bpurchase\b|\binvest(?:ment)?\b|\badd\b|\bspend\b|"
    r"\bsell\b|\bbudget\b|\bworth\b|\bshares?\b|\bunits?\b|"
    r"\u0e0b\u0e37\u0e49\u0e2d|\u0e25\u0e07\u0e17\u0e38\u0e19|\u0e40\u0e1e\u0e34\u0e48\u0e21|"
    r"\u0e02\u0e32\u0e22|\u0e07\u0e1a\u0e25\u0e07\u0e17\u0e38\u0e19|\u0e2b\u0e38\u0e49\u0e19)"
)
_MONEY_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9.])(?P<leading_sign>[-+]?)\s*(?:"
    r"(?P<prefix_currency>\$|\u0e3f)\s*(?P<inner_sign>[-+]?)\s*"
    r"(?P<prefix_amount>\d+(?:\.\d+)?)(?![\d.%])|"
    r"(?P<suffix_amount>\d+(?:\.\d+)?)(?![\d.%])\s*"
    r"(?P<suffix_currency>USD|THB|dollars?|baht|\u0e1a\u0e32\u0e17|\u0e14\u0e2d\u0e25\u0e25\u0e32\u0e23\u0e4c|\u0e3f|\$)(?![A-Za-z]))",
    re.IGNORECASE,
)

Clause = Tuple[int, int, str]


@dataclass
class WhatIfQuestion:
    """What the question asks for. A number that is not understood, or can mean two things, stops the sum of a purchase."""

    clean: str
    scenario_price_currency: str
    numbers_read: Set[Tuple[int, int]] = field(default_factory=set)
    percentage_ambiguities: List[str] = field(default_factory=list)
    allocation_pct: Optional[str] = None
    price_drop_pct: Optional[str] = None
    explicit_shares: Optional[str] = None
    explicit_share_action: str = "NONE"
    explicit_share_ambiguous: bool = False
    scenario_price: Optional[str] = None
    scenario_price_span: Optional[Tuple[int, int]] = None
    transaction_money_candidates: List[Tuple[str, str, Tuple[int, int], str]] = field(default_factory=list)
    budget_amount: Optional[str] = None
    budget_currency: Optional[str] = None
    budget_ambiguous: bool = False
    transaction_action: str = "NONE"
    unclassified_numeric_values: List[str] = field(default_factory=list)
    currency_conversion_missing: bool = False
    clarification_reasons: List[str] = field(default_factory=list)
    needs_clarification: bool = False
    calculation_status: str = "no_transaction_parameters"


def read_question(question: str, stock_currency: str, usd_thb_fx: Optional[str]) -> WhatIfQuestion:
    clean = (question or "").replace("\u2212", "-").replace(",", "")
    q = WhatIfQuestion(clean=clean, scenario_price_currency=stock_currency)
    clauses = _clauses(clean)
    _read_percentages(q)
    _read_shares(q, clauses)
    _read_price(q)
    _read_budget(q, clauses)
    _decide_direction(q)
    _find_doubts(q, stock_currency, usd_thb_fx)
    return q


def _clauses(clean: str) -> List[Clause]:
    clauses: List[Clause] = []
    numeric_token_spans = _numeric_token_spans(clean)
    clause_start = 0
    for boundary in _TRANSACTION_CLAUSE_BOUNDARY_RE.finditer(clean):
        if boundary.group(0).strip() == "." and any(
            span_start < boundary.start() < span_end
            for span_start, span_end in numeric_token_spans
        ):
            continue
        if boundary.start() > clause_start:
            clauses.append((clause_start, boundary.start(), clean[clause_start:boundary.start()]))
        clause_start = boundary.end()
    if clause_start < len(clean):
        clauses.append((clause_start, len(clean), clean[clause_start:]))
    return clauses


def _clause_for_span(clean: str, clauses: Sequence[Clause], span: Tuple[int, int]) -> str:
    for clause_start, clause_end, clause_text in clauses:
        if clause_start <= span[0] < clause_end:
            return clause_text
    return clean


def _transaction_action(clause: str) -> str:
    has_negative_buy = bool(_NEGATIVE_ACTION_RE.search(clause))
    positive_clause = _NEGATIVE_ACTION_RE.sub(" ", clause)
    has_buy = bool(_SHARE_ACTION_RE.search(positive_clause))
    has_sell = bool(_SELL_ACTION_RE.search(clause))
    has_held = bool(_HELD_ACTION_RE.search(clause))
    if has_negative_buy and has_buy:
        return "AMBIGUOUS"
    if has_negative_buy:
        return "NEGATED"
    if has_buy and has_sell:
        return "AMBIGUOUS"
    if has_sell:
        return "SELL"
    if has_buy:
        return "BUY"
    if has_held:
        return "HELD"
    return "NONE"


def _cue_distance(cue: re.Match[str], pct_match: re.Match[str], window_start: int) -> int:
    if cue.end() <= pct_match.start() - window_start:
        return pct_match.start() - window_start - cue.end()
    if cue.start() >= pct_match.end() - window_start:
        return cue.start() - (pct_match.end() - window_start)
    return 0


def _read_percentages(q: WhatIfQuestion) -> None:
    """A percentage belongs to the nearest word: a share of the portfolio or a fall of the price."""
    pct_matches = list(re.finditer(r"(?<![\d.])([-+]?\d+(?:\.\d+)?)\s*%", q.clean))

    allocation_pct_candidates: list[str] = []
    price_drop_pct_candidates: list[str] = []
    for pct_match in pct_matches:
        window_start = max(0, pct_match.start() - 64)
        window_end = min(len(q.clean), pct_match.end() + 32)
        window = q.clean[window_start:window_end]
        allocation_cues = list(_ALLOCATION_CUE_RE.finditer(window))
        price_drop_cues = list(_PRICE_DROP_CUE_RE.finditer(window))

        allocation_distance = min((_cue_distance(c, pct_match, window_start) for c in allocation_cues), default=None)
        price_distance = min((_cue_distance(c, pct_match, window_start) for c in price_drop_cues), default=None)
        if allocation_distance is not None and (
            price_distance is None or allocation_distance < price_distance
        ):
            allocation_pct_candidates.append(pct_match.group(1))
            q.numbers_read.add(pct_match.span(1))
        elif price_distance is not None and (
            allocation_distance is None or price_distance < allocation_distance
        ):
            price_drop_pct_candidates.append(pct_match.group(1))
            q.numbers_read.add(pct_match.span(1))

    allocation_pct_values = list(dict.fromkeys(allocation_pct_candidates))
    price_drop_pct_values = list(dict.fromkeys(price_drop_pct_candidates))
    q.allocation_pct = allocation_pct_values[0] if len(allocation_pct_values) == 1 else None
    q.price_drop_pct = price_drop_pct_values[0] if len(price_drop_pct_values) == 1 else None
    if len(allocation_pct_values) > 1:
        q.percentage_ambiguities.append("multiple_allocation_percentages")
    if len(price_drop_pct_values) > 1:
        q.percentage_ambiguities.append("multiple_price_drop_percentages")


def _read_shares(q: WhatIfQuestion, clauses: Sequence[Clause]) -> None:
    shares_matches = list(re.finditer(
        r"(?<![\d.])(?P<sign>[-+]?)(?P<amount>\d+(?:\.\d+)?)\s*(?:\u0e2b\u0e38\u0e49\u0e19|shares?|units?)",
        q.clean,
        re.IGNORECASE,
    ))
    q.explicit_share_ambiguous = len(shares_matches) > 1
    if len(shares_matches) == 1:
        shares_m = shares_matches[0]
        q.explicit_share_action = _transaction_action(_clause_for_span(q.clean, clauses, shares_m.span()))
        if q.explicit_share_action == "BUY":
            q.explicit_shares = f"{shares_m.group('sign')}{shares_m.group('amount')}"
            q.numbers_read.add(shares_m.span("amount"))


def _read_price(q: WhatIfQuestion) -> None:
    price_m = re.search(
        r"(?i)(?:\u0e23\u0e32\u0e04\u0e32(?:\u0e25\u0e07(?:\u0e21\u0e32|\u0e40\u0e2b\u0e25\u0e37\u0e2d)?|"
        r"\u0e1b\u0e23\u0e31\u0e1a(?:\u0e15\u0e31\u0e27)?\u0e25\u0e07(?:\u0e40\u0e2b\u0e25\u0e37\u0e2d)?|"
        r"\u0e2d\u0e22\u0e39\u0e48\u0e17\u0e35\u0e48|\u0e40\u0e2b\u0e25\u0e37\u0e2d|"
        r"\u0e17\u0e35\u0e48|\u0e40\u0e1b\u0e49\u0e32\u0e2b\u0e21\u0e32\u0e22)?|\bat\b|\bprice\s*(?:at|of|=)?)"
        r"\s*(?:\u0e40\u0e1b\u0e47\u0e19|\u0e16\u0e36\u0e07|\u0e23\u0e30\u0e14\u0e31\u0e1a)?"
        r"\s*(?P<leading_sign>[-+]?)(?P<prefix_currency>USD\b|THB\b|\$|\u0e3f)?\s*(?P<inner_sign>[-+]?)\s*(?<![\d.])(?P<amount>\d+(?:\.\d+)?)(?![\d.%])"
        r"\s*(?P<suffix_currency>USD\b|THB\b|dollars?\b|baht\b|\u0e1a\u0e32\u0e17|\u0e14\u0e2d\u0e25\u0e25\u0e32\u0e23\u0e4c|\u0e3f)?",
        q.clean,
    )
    q.scenario_price = (f"{price_m.group('leading_sign') or price_m.group('inner_sign')}{price_m.group('amount')}" if price_m else None)
    q.scenario_price_span = price_m.span("amount") if price_m else None
    if price_m is not None:
        currency_token = price_m.group("prefix_currency") or price_m.group("suffix_currency") or ""
        currency_upper = currency_token.upper()
        if currency_upper in ("$", "USD", "DOLLAR", "DOLLARS", "\u0e14\u0e2d\u0e25\u0e25\u0e32\u0e23\u0e4c"):
            q.scenario_price_currency = "USD"
        elif currency_upper in ("THB", "BAHT", "\u0e1a\u0e32\u0e17", "\u0e3f"):
            q.scenario_price_currency = "THB"
        q.numbers_read.add(q.scenario_price_span)


def _read_budget(q: WhatIfQuestion, clauses: Sequence[Clause]) -> None:
    budget_candidates: list[Tuple[str, str, Tuple[int, int], str]] = []
    for money_match in _MONEY_TOKEN_RE.finditer(q.clean):
        amount_group = "prefix_amount" if money_match.group("prefix_amount") else "suffix_amount"
        currency_token = money_match.group("prefix_currency") or money_match.group("suffix_currency") or ""
        amount_span = money_match.span(amount_group)
        sign = money_match.group("leading_sign") or money_match.group("inner_sign") or ""
        amount_value = f"{sign}{money_match.group(amount_group)}"
        q.numbers_read.add(amount_span)
        if q.scenario_price_span is not None and max(amount_span[0], q.scenario_price_span[0]) < min(amount_span[1], q.scenario_price_span[1]):
            continue
        currency_upper = currency_token.upper()
        currency = "USD" if currency_upper in (
            "$", "USD", "DOLLAR", "DOLLARS", "\u0e14\u0e2d\u0e25\u0e25\u0e32\u0e23\u0e4c"
        ) else "THB"
        context_start = max(0, money_match.start() - 48)
        context_end = min(len(q.clean), money_match.end() + 48)
        if not _BUDGET_CONTEXT_RE.search(q.clean[context_start:context_end]):
            continue
        action = _transaction_action(_clause_for_span(q.clean, clauses, amount_span))
        candidate = (amount_value, currency, amount_span, action)
        q.transaction_money_candidates.append(candidate)
        if action == "BUY":
            budget_candidates.append(candidate)

    budget_span: Optional[Tuple[int, int]] = None
    q.budget_ambiguous = len(q.transaction_money_candidates) > 1
    if len(q.transaction_money_candidates) == 1 and len(budget_candidates) == 1:
        q.budget_amount, q.budget_currency, budget_span, _action = budget_candidates[0]
    if budget_span is not None:
        q.numbers_read.add(budget_span)


def _decide_direction(q: WhatIfQuestion) -> None:
    observed_actions = {candidate[3] for candidate in q.transaction_money_candidates}
    if q.explicit_share_action != "NONE":
        observed_actions.add(q.explicit_share_action)
    if q.budget_ambiguous or q.explicit_share_ambiguous or "AMBIGUOUS" in observed_actions:
        q.transaction_action = "AMBIGUOUS"
    elif "SELL" in observed_actions:
        q.transaction_action = "SELL"
    elif "NEGATED" in observed_actions:
        q.transaction_action = "NEGATED"
    elif "HELD" in observed_actions:
        q.transaction_action = "HELD"
    elif "BUY" in observed_actions:
        q.transaction_action = "BUY"
    elif q.transaction_money_candidates:
        q.transaction_action = "UNSPECIFIED"
    else:
        q.transaction_action = "NONE"


def _find_doubts(q: WhatIfQuestion, stock_currency: str, usd_thb_fx: Optional[str]) -> None:
    q.unclassified_numeric_values = [
        number_match.group(0)
        for number_match in re.finditer(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])", q.clean)
        if not any(
            number_match.start() >= span[0] and number_match.end() <= span[1]
            for span in q.numbers_read
        )
    ]
    if q.unclassified_numeric_values:
        q.clarification_reasons.append("unclassified_numeric_inputs")
    q.clarification_reasons.extend(q.percentage_ambiguities)
    if q.budget_ambiguous:
        q.clarification_reasons.append("multiple_budget_amounts")
    if q.explicit_share_ambiguous:
        q.clarification_reasons.append("multiple_explicit_share_amounts")
    if q.transaction_action in ("SELL", "NEGATED"):
        q.clarification_reasons.append("unsupported_transaction_direction")
    elif q.transaction_action in ("HELD", "UNSPECIFIED", "AMBIGUOUS"):
        q.clarification_reasons.append("purchase_intent_missing_or_ambiguous")
    q.currency_conversion_missing = bool(
        usd_thb_fx is None
        and (
            (q.scenario_price is not None and q.scenario_price_currency != stock_currency)
            or (q.budget_amount is not None and q.budget_currency != stock_currency)
        )
    )
    if q.currency_conversion_missing:
        q.clarification_reasons.append("fx_conversion_missing")
    q.clarification_reasons.extend(_numbers_out_of_range(q))
    q.needs_clarification = bool(q.clarification_reasons)
    has_scenario_parameters = any(
        value is not None
        for value in (q.allocation_pct, q.price_drop_pct, q.explicit_shares, q.scenario_price, q.budget_amount)
    )
    q.calculation_status = (
        "needs_clarification"
        if q.needs_clarification
        else ("calculated" if has_scenario_parameters else "no_transaction_parameters")
    )


def _numbers_out_of_range(q: WhatIfQuestion) -> List[str]:
    invalid_numeric_parameters = []
    for parameter_name, parameter_value in (
        ("budget_amount", q.budget_amount),
        ("explicit_shares", q.explicit_shares),
        ("scenario_price", q.scenario_price),
    ):
        if parameter_value is None:
            continue
        try:
            parameter_decimal = Decimal(parameter_value)
            if not parameter_decimal.is_finite() or parameter_decimal <= 0:
                invalid_numeric_parameters.append(f"{parameter_name}_must_be_positive")
        except (InvalidOperation, ValueError):
            invalid_numeric_parameters.append(f"{parameter_name}_invalid")
    for parameter_name, parameter_value in (
        ("allocation_pct", q.allocation_pct),
        ("price_drop_pct", q.price_drop_pct),
    ):
        if parameter_value is None:
            continue
        try:
            parameter_decimal = Decimal(parameter_value)
            if not parameter_decimal.is_finite() or not Decimal("0") <= parameter_decimal <= Decimal("100"):
                invalid_numeric_parameters.append(f"{parameter_name}_outside_0_to_100")
        except (InvalidOperation, ValueError):
            invalid_numeric_parameters.append(f"{parameter_name}_invalid")
    return invalid_numeric_parameters


_SCRIPT: Tuple[str, ...] = (
    "result = {",
    "    'question': question,",
    "    'stock_currency': stock_currency,",
    "    'current_price': str(current_price) if current_price is not None else None,",
    "    'units_held': str(units_held),",
    "    'avg_cost': str(avg_cost),",
    "    'nav_thb': str(nav_thb),",
    "    'calculation_status': calculation_status,",
    "    'transaction_action': transaction_action,",
    "    'scenario_supported': calculation_status != 'needs_clarification',",
    "    'clarification_reasons': clarification_reasons,",
    "    'unclassified_numeric_values': unclassified_numeric_values,",
    "}",
    "if currency_conversion_missing:",
    "    result['fx_conversion_missing'] = 'USD/THB FX rate not available in packet; cannot convert amounts safely'",
    "if usd_thb_fx is not None:",
    "    result['usd_thb_fx_rate'] = str(usd_thb_fx)",
    "if current_price and units_held > 0 and avg_cost > 0:",
    "    cost_total = units_held * avg_cost",
    "    mkt_val = units_held * current_price",
    "    pnl_pct = ((current_price / avg_cost) - Decimal('1')) * Decimal('100')",
    "    result['position_pnl_pct'] = str(pnl_pct.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))",
    "    result['position_cost_basis'] = str(cost_total.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))",
    "    result['position_market_value'] = str(mkt_val.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))",
    "effective_price = current_price",
    "if scenario_price is not None and scenario_price <= 0:",
    "    effective_price = None",
    "if scenario_price is not None and scenario_price > 0:",
    "    result['scenario_price'] = str(scenario_price.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))",
    "    result['scenario_price_currency'] = scenario_price_currency",
    "    scenario_price_in_stock_ccy = scenario_price",
    "    if scenario_price_currency != stock_currency:",
    "        if usd_thb_fx is not None and usd_thb_fx > 0:",
    "            if scenario_price_currency == 'THB' and stock_currency == 'USD':",
    "                scenario_price_in_stock_ccy = scenario_price / usd_thb_fx",
    "            elif scenario_price_currency == 'USD' and stock_currency == 'THB':",
    "                scenario_price_in_stock_ccy = scenario_price * usd_thb_fx",
    "            else:",
    "                scenario_price_in_stock_ccy = None",
    "        else:",
    "            scenario_price_in_stock_ccy = None",
    "        if scenario_price_in_stock_ccy is None:",
    "            result['fx_conversion_missing'] = 'USD/THB FX rate not available in packet; cannot convert scenario price safely'",
    "    if scenario_price_in_stock_ccy is not None:",
    "        effective_price = scenario_price_in_stock_ccy",
    "        result['scenario_price_in_stock_currency'] = str(scenario_price_in_stock_ccy.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))",
    "if allocation_pct is not None and Decimal('0') <= allocation_pct <= Decimal('100') and nav_thb > 0:",
    "    alloc_amt = (nav_thb * allocation_pct / Decimal('100')).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)",
    "    result['target_allocation_pct'] = str(allocation_pct)",
    "    result['target_allocation_thb'] = str(alloc_amt)",
    "if price_drop_pct is not None and Decimal('0') <= price_drop_pct <= Decimal('100') and current_price and current_price > 0:",
    "    discounted = (current_price * (Decimal('1') - price_drop_pct / Decimal('100'))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)",
    "    result['price_drop_percent'] = str(price_drop_pct)",
    "    result['price_after_drop_pct'] = str(discounted)",
    "    if scenario_price is None:",
    "        effective_price = discounted",
    "added_shares = None",
    "if not transaction_calculation_blocked and budget_amount is not None and budget_amount > 0 and effective_price is not None and effective_price > 0:",
    "    result['budget_amount'] = str(budget_amount)",
    "    result['budget_currency'] = budget_currency",
    "    budget_in_stock_ccy = budget_amount",
    "    if budget_currency == 'THB' and stock_currency == 'USD':",
    "        if usd_thb_fx is not None and usd_thb_fx > 0:",
    "            budget_in_stock_ccy = budget_amount / usd_thb_fx",
    "            result['budget_converted_usd'] = str(budget_in_stock_ccy.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))",
    "        else:",
    "            budget_in_stock_ccy = None",
    "            result['fx_conversion_missing'] = 'USD/THB FX rate not available in packet; cannot convert THB to USD safely'",
    "    elif budget_currency == 'USD' and stock_currency == 'THB':",
    "        if usd_thb_fx is not None and usd_thb_fx > 0:",
    "            budget_in_stock_ccy = budget_amount * usd_thb_fx",
    "            result['budget_converted_thb'] = str(budget_in_stock_ccy.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))",
    "        else:",
    "            budget_in_stock_ccy = None",
    "            result['fx_conversion_missing'] = 'USD/THB FX rate not available in packet; cannot convert USD to THB safely'",
    "    if budget_in_stock_ccy is not None and budget_in_stock_ccy > 0 and explicit_shares is None:",
    "        added_shares = (budget_in_stock_ccy / effective_price).quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP)",
    "        result['estimated_shares_at_effective_price'] = str(added_shares)",
    "if not transaction_calculation_blocked and explicit_shares is not None and explicit_shares > 0 and effective_price is not None and effective_price > 0:",
    "    added_shares = explicit_shares",
    "if added_shares is not None and added_shares > 0 and effective_price is not None and effective_price > 0:",
    "    result['if_add_units'] = str(added_shares)",
    "    result['additional_cost_in_stock_ccy'] = str((added_shares * effective_price).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))",
    "    if units_held > 0 and avg_cost > 0:",
    "        new_units = units_held + added_shares",
    "        blended = ((units_held * avg_cost) + (added_shares * effective_price)) / new_units",
    "        result['blended_avg_cost'] = str(blended.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))",
    "        result['new_total_units'] = str(new_units.quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP))",
    "print(json.dumps(result, ensure_ascii=True))",
)


def write_script(
    question: str, q: WhatIfQuestion, *, stock_currency: str, cur_price: Optional[str], usd_thb_fx: Optional[str], pg: Any,
) -> str:
    code_lines = [
        "from decimal import Decimal, ROUND_HALF_UP",
        "import json",
        f"question = {question!r}",
        f"stock_currency = {stock_currency!r}",
        f"current_price = Decimal({cur_price!r}) if {cur_price is not None!r} else None",
        f"units_held = Decimal({pg.units!r}) if {pg.units is not None!r} else Decimal('0')",
        f"avg_cost = Decimal({pg.avg_cost!r}) if {pg.avg_cost is not None!r} else Decimal('0')",
        f"nav_thb = Decimal({pg.portfolio_total_nav_thb!r}) if {pg.portfolio_total_nav_thb is not None!r} else Decimal('0')",
        f"usd_thb_fx = Decimal({usd_thb_fx!r}) if {usd_thb_fx is not None!r} else None",
        f"allocation_pct = Decimal({q.allocation_pct!r}) if {q.allocation_pct is not None!r} else None",
        f"price_drop_pct = Decimal({q.price_drop_pct!r}) if {q.price_drop_pct is not None!r} else None",
        f"explicit_shares = Decimal({q.explicit_shares!r}) if {q.explicit_shares is not None!r} else None",
        f"scenario_price = Decimal({q.scenario_price!r}) if {q.scenario_price is not None!r} else None",
        f"scenario_price_currency = {q.scenario_price_currency!r}",
        f"transaction_action = {q.transaction_action!r}",
        f"currency_conversion_missing = {q.currency_conversion_missing!r}",
        f"budget_amount = Decimal({q.budget_amount!r}) if {q.budget_amount is not None!r} else None",
        f"budget_currency = {q.budget_currency!r}",
        f"transaction_calculation_blocked = {q.needs_clarification!r}",
        f"calculation_status = {q.calculation_status!r}",
        f"clarification_reasons = {q.clarification_reasons!r}",
        f"unclassified_numeric_values = {q.unclassified_numeric_values!r}",
        *_SCRIPT,
    ]
    return "\n".join(code_lines)


_NUMERIC_TOKEN_RE = re.compile(r"(?<![\d.])[-+]?\d+(?:\.\d+)?(?![\d.])")


def _numeric_token_spans(text: str) -> List[Tuple[int, int]]:
    """Return signed decimal spans so clause splitting never treats a decimal point as punctuation."""
    return [match.span() for match in _NUMERIC_TOKEN_RE.finditer(text or "")]
