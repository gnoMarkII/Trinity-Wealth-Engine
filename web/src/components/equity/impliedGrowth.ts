// Reverse DCF implied growth. When the solver hit a bound ("bounded_extreme") the value is the
// bound of the search range, not a measurement: show it as "> 60.0%" / "< -20.0%".
export function formatImpliedGrowth(
  pct: number | null | undefined,
  solverStatus: string | null | undefined,
): string {
  if (pct === null || pct === undefined) return 'N/A'
  const text = `${pct.toFixed(1)}%`
  if (solverStatus !== 'bounded_extreme') return text
  return pct >= 0 ? `> ${text}` : `< ${text}`
}
