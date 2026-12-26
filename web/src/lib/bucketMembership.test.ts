import { describe, expect, it } from 'vitest'
import { isUnassigned } from './bucketMembership'

const targets = [{ bucket_id: 'core', name: 'Core', target_percent: 100, color: null }]

describe('isUnassigned', () => {
  it.each([
    [null, true],
    [' ', true],
    ['unassigned', true],
    ['cash', true], // cash falls back to "cash" even when the plan has no such bucket
    ['core', false],
  ])('bucket %s', (bucket_id, expected) => {
    expect(isUnassigned({ bucket_id }, targets)).toBe(expected)
  })

  it('trusts the bucket of a holding while the plan is not known', () => {
    expect(isUnassigned({ bucket_id: 'core' }, [])).toBe(false)
    expect(isUnassigned({ bucket_id: null }, [])).toBe(true)
  })
})
