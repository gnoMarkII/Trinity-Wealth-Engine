import { afterEach, expect, it, vi } from 'vitest'
import { api } from './client'

afterEach(() => vi.unstubAllGlobals())

it('says in Thai that the server cannot be reached', async () => {
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
  await expect(api.me()).rejects.toThrow('ติดต่อเซิร์ฟเวอร์ไม่ได้')
})

it('leaves a cancelled request as it is', async () => {
  const cancelled = new DOMException('The operation was aborted.', 'AbortError')
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(cancelled))
  await expect(api.me()).rejects.toBe(cancelled)
})
