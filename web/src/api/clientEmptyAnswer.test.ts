import { afterEach, expect, it, vi } from 'vitest'
import { api } from './client'

afterEach(() => vi.unstubAllGlobals())

it('takes an order that is only confirmed, without a body, as done', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(null, { status: 202, headers: { 'content-length': '0' } })))
  await expect(api.runArena()).resolves.toBeUndefined()
  await expect(api.seeToArenaData({ step: 'start', fetch_again: null })).resolves.toBeUndefined()
})
