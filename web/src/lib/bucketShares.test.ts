import { describe, expect, it } from 'vitest'
import { FULL, moveShare, splitInProportion } from './bucketShares'

const sum = (values: number[]) => values.reduce((a, b) => a + b, 0)

describe('bucket shares', () => {
  it('always add up to exactly 100%', () => {
    expect(splitInProportion([1, 1, 1], FULL)).toEqual([3334, 3333, 3333])
    const today = splitInProportion([29230, 123513, 399454, 14462], FULL)
    for (let v = 0; v <= FULL; v += 100) {
      const moved = moveShare(today, 2, v, today)
      expect(sum(moved)).toBe(FULL)
      expect(moved[2]).toBe(v)
      expect(Math.min(...moved)).toBeGreaterThanOrEqual(0)
    }
  })

  it('keeps the proportions of the others, also after they were all at zero', () => {
    expect(moveShare([5000, 3000, 2000], 0, 0, [5000, 3000, 2000])).toEqual([0, 6000, 4000])
    expect(moveShare([FULL, 0, 0], 0, 5000, [5000, 3000, 2000])).toEqual([5000, 3000, 2000])
  })
})
