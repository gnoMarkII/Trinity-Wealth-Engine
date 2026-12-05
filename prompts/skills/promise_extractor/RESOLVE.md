Promise {{promise_id}} was made by {{speaker}} on the {{made_in}} call:
  "{{quote}}"
  Metric: {{metric}}. Target: {{target_desc}} {{unit}}. Due: {{due}}. Basis: {{basis}}.

Search the {{resolving_quarter}} transcript (and grace quarter {{grace_quarter}}) for what actually happened. Look for the metric name, product name, synonyms, and analyst questions about it.

Decide the status using this order, first match wins:
 - Restated: management explicitly changed the target before it was due → direction raised/lowered, new target.
 - Delivered: range → actual within or above; floor → actual >= low; ceiling → actual <= high; point → within tolerance (USD metrics +-1%, margins +-0.5 pt, EPS +-3%, counts/growth +-3%) or better; direction → held; milestone → confirmed on/before due.
 - Partial: numeric shortfall up to 5% (1 pt for margins) beyond tolerance; milestone <= 1 quarter late or delivered in reduced scope.
 - Missed: worse than Partial, and management acknowledged it.
 - Quietly dropped: due + 1 quarter passed, nothing delivered, never mentioned again, never restated.
 - Unverifiable: due passed, but transcript does not provide sufficient data to judge.

TRANSCRIPT TEXT:
{{transcript_text}}

Return JSON only:
{
  "status": "Delivered" | "Partial" | "Missed" | "Restated" | "Quietly dropped" | "Unverifiable",
  "restated_direction": "raised" | "lowered" | null,
  "resolved_in": "{{resolving_quarter}}",
  "evidence_quote": "verbatim from the resolving transcript, max 40 words",
  "outcome_value": number | null,
  "notes": "basis mismatches, ambiguity, why this status",
  "notes_th": "the same note in natural Thai"
}
If nothing in the transcript speaks to this promise, return status Unverifiable with an empty evidence_quote — never invent a quote.
