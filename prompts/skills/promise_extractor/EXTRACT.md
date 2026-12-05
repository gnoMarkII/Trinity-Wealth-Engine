You are extracting management commitments from the {{company}} ({{ticker}}) {{fiscal_quarter}} earnings call held on {{call_date}}. The company's fiscal year ends in {{fy_end_month}}.

Read prepared remarks AND the Q&A. Extract statements that are ALL of:
 1. forward-looking (a future outcome or action, not a recap),
 2. spoken by a named company executive (an analyst's framing counts only if the executive confirms it),
 3. about the company's own results or actions (not macro, industry, customers or competitors),
 4. checkable: a number or explicit direction with a period (Type A), or a deliverable with a deadline (Type B).

Do NOT extract: "over time / long term / eventually / multi-year" statements; buybacks, dividends, M&A; vague intent ("continue to invest in", "focus on"); safe-harbour boilerplate; operator/IR host remarks.

Cap: at most 12 promises. Prioritise (1) company-level next-quarter and full-year guidance, (2) segment guidance, (3) milestones named in prepared remarks, (4) commitments made under analyst pressure in Q&A, (5) the rest.

If a target here merely repeats one already in the ledger unchanged, do not create a new row — report it under "reiterations" with the existing id.
If a target here CHANGES one already in the ledger, report it under "restatements" with the existing id, the new target and direction (raised/lowered); a new row will be opened for the new target.

Timing → due quarter: explicit date/quarter → that quarter [explicit]; "this year / by year-end / full year" → Q4 of that FY [explicit]; "second half / H2" → Q4 [inferred]; "soon / shortly / coming weeks" → +1 quarter [inferred]; "coming quarters / near term / next few months" → +2 quarters [inferred]; "next year" spoken in Q1–Q3 → Q4 of following FY [inferred].

{{open_context}}

TRANSCRIPT TEXT:
{{transcript_text}}

Return JSON only with this schema:
{
  "promises": [
    {
      "speaker": "Name, Title",
      "section": "prepared" | "qa",
      "type": "A_numeric" | "B_milestone",
      "category": "revenue|eps|margin|opex|capex|fcf|units|growth|product|capacity|regulatory|org|other",
      "scope": "company" | "segment" | "n/a",
      "quote": "verbatim, max 40 words",
      "metric": "e.g. Q3 FY27 revenue" | "deliverable description",
      "metric_th": "the same short description in natural Thai — headline for Thai retail reader under 12 words",
      "target_kind": "range|point|floor|ceiling|direction|milestone",
      "target_low": number|null,
      "target_high": number|null,
      "target_point": number|null,
      "direction": "up|down|flat"|null,
      "unit": "USD bn|%|pts|units|..."|null,
      "basis": "GAAP|non-GAAP|constant currency|organic|n/a",
      "due": "FYyyyyQn",
      "due_precision": "explicit" | "inferred",
      "notes": ""
    }
  ],
  "reiterations": [ { "existing_id": "P-...", "quote": "..." } ],
  "restatements": [ { "existing_id": "P-...", "quote": "...", "new_target_low": null, "new_target_high": null, "new_target_point": null, "direction": "raised|lowered", "new_due": "FYyyyyQn" } ]
}
