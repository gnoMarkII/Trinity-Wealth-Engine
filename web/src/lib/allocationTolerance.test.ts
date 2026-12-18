import { describe, expect, it } from 'vitest'
import { ALLOCATION_SUM_TOLERANCE, isAllocationSum100 } from './allocationTolerance'

describe('isAllocationSum100', () => {
  it('uses the backend 0.01pp tolerance', () => {
    expect(ALLOCATION_SUM_TOLERANCE).toBe(0.01)
    expect(isAllocationSum100(100)).toBe(true)
    expect(isAllocationSum100(33.33 + 33.33 + 33.34)).toBe(true)
    expect(isAllocationSum100(100.01)).toBe(true)
    expect(isAllocationSum100(99.99)).toBe(true)
  })

  it('rejects totals the API would reject', () => {
    expect(isAllocationSum100(100.02)).toBe(false)
    expect(isAllocationSum100(99.95)).toBe(false)
    expect(isAllocationSum100(99.9)).toBe(false)
  })
})
