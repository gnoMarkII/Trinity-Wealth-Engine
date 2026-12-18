import { describe, expect, it } from 'vitest'
import {
  DEFAULT_STALE_REASON,
  countStaleObservables,
  isIndicatorStale,
  isSyncedAfterEvaluation,
  staleReasonOf,
} from './macroFreshness'

describe('macroFreshness', () => {
  it('treats invalid or non-verified items as stale', () => {
    expect(isIndicatorStale({ is_valid: true, status: 'verified' })).toBe(false)
    expect(isIndicatorStale({})).toBe(false)
    expect(isIndicatorStale(null)).toBe(false)
    expect(isIndicatorStale({ is_valid: false, status: 'verified' })).toBe(true)
    expect(isIndicatorStale({ status: 'stale' })).toBe(true)
    expect(isIndicatorStale({ status: 'unavailable' })).toBe(true)
  })

  it('returns the backend reason or a default one', () => {
    expect(staleReasonOf({ stale_reason: ' too old ' })).toBe('too old')
    expect(staleReasonOf({ stale_reason: '' })).toBe(DEFAULT_STALE_REASON)
  })

  it('counts stale observables in a registry', () => {
    expect(
      countStaleObservables({
        a: { status: 'verified', is_valid: true },
        b: { status: 'stale', is_valid: false },
        c: { is_valid: false },
      })
    ).toBe(2)
    expect(countStaleObservables(undefined)).toBe(0)
  })

  it('detects data synced after the report was evaluated', () => {
    expect(isSyncedAfterEvaluation('2026-12-18T21:11:32', '2026-12-13T16:02:29')).toBe(true)
    expect(isSyncedAfterEvaluation('2026-12-12T09:00:00', '2026-12-13T16:02:29')).toBe(false)
    expect(isSyncedAfterEvaluation(null, '2026-12-13T16:02:29')).toBe(false)
    expect(isSyncedAfterEvaluation('garbage', '2026-12-13')).toBe(false)
  })
})
