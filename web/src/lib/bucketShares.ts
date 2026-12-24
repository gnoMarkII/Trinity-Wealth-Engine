/** Shares are whole hundredths of a percent, so that they always add up to exactly 100%. */
export const FULL = 10_000

/** Splits `total` in proportion to the weights; equally when they are all zero. */
export function splitInProportion(weights: number[], total: number): number[] {
  const sum = weights.reduce((a, b) => a + b, 0)
  const exact = weights.map((w) => (sum > 0 ? (w / sum) * total : total / weights.length))
  const parts = exact.map(Math.floor)
  let left = total - parts.reduce((a, b) => a + b, 0)
  const byRemainder = exact.map((e, i) => ({ i, rest: e - Math.floor(e) })).sort((a, b) => b.rest - a.rest)
  for (const { i } of byRemainder) {
    if (left <= 0) break
    parts[i] = (parts[i] ?? 0) + 1
    left -= 1
  }
  return parts
}

/** Gives one bucket a new share; the others keep their proportions, or today's when they were all at zero. */
export function moveShare(shares: number[], index: number, value: number, today: number[]): number[] {
  if (shares.length < 2) return shares
  const others = shares.filter((_, i) => i !== index)
  const weights = others.some((s) => s > 0) ? others : today.filter((_, i) => i !== index)
  const parts = splitInProportion(weights, FULL - value)
  parts.splice(index, 0, value)
  return parts
}
