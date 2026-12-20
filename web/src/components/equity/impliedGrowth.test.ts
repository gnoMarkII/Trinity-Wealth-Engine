import { describe, expect, it } from 'vitest'
import { formatImpliedGrowth } from './impliedGrowth'

describe('formatImpliedGrowth', () => {
  it('shows a solved value as is', () => {
    expect(formatImpliedGrowth(12.345, 'converged')).toBe('12.3%')
  })
  it('marks solver bounds as open-ended', () => {
    expect(formatImpliedGrowth(60, 'bounded_extreme')).toBe('> 60.0%')
    expect(formatImpliedGrowth(-20, 'bounded_extreme')).toBe('< -20.0%')
  })
  it('handles a missing value', () => {
    expect(formatImpliedGrowth(null, 'bounded_extreme')).toBe('N/A')
    expect(formatImpliedGrowth(undefined, undefined)).toBe('N/A')
  })
})
