// @vitest-environment node — test ล้วนๆ ไม่แตะ DOM ข้าม jsdom ให้รันเร็วขึ้น
import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError, cachedGet, invalidateApiCache, setUnauthorizedHandler } from './client'

function mockFetchOnce(response: Partial<Response> & { jsonBody?: unknown }) {
  const { jsonBody, ...rest } = response
  const fetchMock = vi.fn().mockResolvedValue({
    ok: true,
    status: 200,
    statusText: 'OK',
    json: jsonBody === undefined ? vi.fn().mockRejectedValue(new Error('no body')) : vi.fn().mockResolvedValue(jsonBody),
    ...rest,
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

afterEach(() => {
  vi.unstubAllGlobals()
  setUnauthorizedHandler(null)
  invalidateApiCache()
})

describe('api client', () => {
  it('variant perception without a reported result returns null without calling the API', async () => {
    const fetchMock = mockFetchOnce({ jsonBody: {} })
    await expect(api.getVariantPerception('NVDA')).resolves.toBeNull()
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('response สำเร็จคืน JSON ที่ parse แล้ว', async () => {
    mockFetchOnce({ jsonBody: { overall_regime: 'Reflation' } })
    const data = await api.getMacroDashboard()
    expect(data.overall_regime).toBe('Reflation')
  })

  it('ส่ง credentials: include และ Content-Type ทุก request (cookie auth)', async () => {
    const fetchMock = mockFetchOnce({ jsonBody: [] })
    await api.listKanbanCards()
    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(init.credentials).toBe('include')
    expect((init.headers as Record<string, string>)['Content-Type']).toBe('application/json')
  })

  it('error ที่มี detail ใน body → ApiError พร้อมข้อความจาก backend', async () => {
    mockFetchOnce({ ok: false, status: 422, statusText: 'Unprocessable', jsonBody: { detail: 'ชื่อการ์ดว่างไม่ได้' } })
    await expect(api.listKanbanCards()).rejects.toMatchObject({ status: 422, message: 'ชื่อการ์ดว่างไม่ได้' })
  })

  it('error ที่ไม่มี JSON body → fallback ไป statusText', async () => {
    mockFetchOnce({ ok: false, status: 502, statusText: 'Bad Gateway' })
    await expect(api.listKanbanCards()).rejects.toMatchObject({ status: 502, message: 'Bad Gateway' })
  })

  it('เจอ 401 กลาง session → เรียก unauthorizedHandler (บังคับกลับหน้า login)', async () => {
    const handler = vi.fn()
    setUnauthorizedHandler(handler)
    mockFetchOnce({ ok: false, status: 401, statusText: 'Unauthorized', jsonBody: { detail: 'session expired' } })
    await expect(api.listKanbanCards()).rejects.toBeInstanceOf(ApiError)
    expect(handler).toHaveBeenCalledOnce()
  })

  it('401 จากการ login (รหัสผ่านผิด) ไม่นับเป็น session หลุด — ไม่เรียก handler', async () => {
    const handler = vi.fn()
    setUnauthorizedHandler(handler)
    mockFetchOnce({ ok: false, status: 401, statusText: 'Unauthorized', jsonBody: { detail: 'รหัสผ่านไม่ถูกต้อง' } })
    await expect(api.login('wrong-password')).rejects.toBeInstanceOf(ApiError)
    expect(handler).not.toHaveBeenCalled()
  })

  it('dispatchJob ส่ง payload ตาม schema ของ backend', async () => {
    const fetchMock = mockFetchOnce({ jsonBody: { job_id: 'j1' } })
    await api.dispatchJob('วิเคราะห์พอร์ต', 'card-1', 'manager', 'both')
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('/api/agents/dispatch')
    expect(JSON.parse(init.body as string)).toEqual({
      instruction: 'วิเคราะห์พอร์ต',
      card_id: 'card-1',
      flow: 'manager',
      scope: 'both',
    })
  })

  it('dispatchJob ส่ง require_approval เมื่อระบุและ resumeJob รองรับ action=reject', async () => {
    const fetchMock = mockFetchOnce({ jsonBody: { job_id: 'j2', status: 'awaiting_approval' } })
    await api.dispatchJob('วิเคราะห์หุ้น INTC', 'card-2', 'manager', 'both', true)
    const [, init1] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(JSON.parse(init1.body as string)).toEqual({
      instruction: 'วิเคราะห์หุ้น INTC',
      card_id: 'card-2',
      flow: 'manager',
      scope: 'both',
      require_approval: true,
    })

    const fetchMock2 = mockFetchOnce({ jsonBody: { job_id: 'j2', status: 'error' } })
    await api.resumeJob('j2', [], [], undefined, undefined, 'reject')
    const [, init2] = fetchMock2.mock.calls[0] as [string, RequestInit]
    expect(JSON.parse(init2.body as string)).toMatchObject({ action: 'reject' })
  })

  it('indicator id ถูก encode ใน URL (กัน id ที่มีอักขระพิเศษพัง path)', async () => {
    const fetchMock = mockFetchOnce({ jsonBody: { points: [] } })
    await api.getMacroIndicatorSeries('obs/weird id', '3m')
    const [url] = fetchMock.mock.calls[0] as [string]
    expect(url).toBe('/api/macro/indicators/obs%2Fweird%20id/series?range=3m')
  })

  it('resumeJob ส่ง approved_pitch_ids ได้ถูกต้อง', async () => {
    const fetchMock = mockFetchOnce({ jsonBody: { job_id: 'j1', status: 'running' } })
    await api.resumeJob('j1', [], [], [], ['pitch-abc'])
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('/api/agents/jobs/j1/resume')
    expect(JSON.parse(init.body as string)).toEqual({
      approved_news_links: [],
      approved_youtube_links: [],
      approved_event_ids: [],
      approved_pitch_ids: ['pitch-abc'],
      unverified_draft_selections: undefined,
      pitch_presentation_styles: {},
      action: 'approve',
    })
  })

  it('summarizeEarningsCall ส่ง POST payload ไปยัง /api/equity/{ticker}/earnings-call/summarize ถูกต้อง', async () => {
    const fetchMock = mockFetchOnce({
      jsonBody: {
        run_id: 'run-1',
        ticker: 'TSM',
        period: 'Q4 2024',
        status: 'completed',
        kanban_status: 'created',
        highlights: 'Highlights text',
        vault_path: '30_Knowledge_Base/Earnings_Calls/TSM/2024-Q4_TSM_Earnings_Call.md',
        kanban_card_id: 'card-123',
        reused_existing_run: false,
        is_idempotent_replay: false,
      },
    })
    const res = await api.summarizeEarningsCall('TSM', 'Q4 2024', 'Transcript text here...')
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('/api/equity/TSM/earnings-call/summarize')
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body as string)).toEqual({
      period: 'Q4 2024',
      transcript: 'Transcript text here...',
    })
    expect(res.ticker).toBe('TSM')
    expect(res.highlights).toBe('Highlights text')
  })

  it('getEarningsCallRun ส่ง GET request ถูกต้อง', async () => {
    const fetchMock = mockFetchOnce({
      jsonBody: {
        run_id: 'run-1',
        ticker: 'TSM',
        period: 'Q4 2024',
        status: 'completed',
        kanban_status: 'created',
        created_at: 100,
        updated_at: 200,
      },
    })
    const res = await api.getEarningsCallRun('TSM', 'run-1')
    const [url] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('/api/equity/TSM/earnings-call/runs/run-1')
    expect(res.run_id).toBe('run-1')
  })

  it('retryEarningsCallRun ส่ง POST request ถูกต้อง', async () => {
    const fetchMock = mockFetchOnce({
      jsonBody: {
        run_id: 'run-1',
        ticker: 'TSM',
        period: 'Q4 2024',
        status: 'completed',
        kanban_status: 'created',
        created_at: 100,
        updated_at: 200,
      },
    })
    const res = await api.retryEarningsCallRun('TSM', 'run-1')
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('/api/equity/TSM/earnings-call/runs/run-1/retry')
    expect(init.method).toBe('POST')
    expect(res.status).toBe('completed')
  })

  it('getEarningsCalls ส่ง GET request ไปยัง /api/equity/{ticker}/earnings-calls ถูกต้อง', async () => {
    const fetchMock = mockFetchOnce({
      jsonBody: {
        ticker: 'TSM',
        total_count: 1,
        items: [
          {
            title: 'TSM Earnings Call Q4 2024',
            ticker: 'TSM',
            period: 'Q4 2024',
            vault_path: '30_Knowledge_Base/Earnings_Calls/TSM/2024-Q4_TSM_Earnings_Call.md',
            highlights: 'Highlights text',
            date: '2026-08-26',
            last_updated: '2026-08-26 23:01:06',
            has_full_transcript: true,
          },
        ],
      },
    })
    const res = await api.getEarningsCalls('TSM')
    const [url] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('/api/equity/TSM/earnings-calls')
    expect(res.total_count).toBe(1)
    expect(res.items[0]?.period).toBe('Q4 2024')
  })

  it('การลองปรับแผนไม่ล้าง cache แต่การบันทึกจริงล้าง', async () => {
    const answer = () => Promise.resolve(new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } }))
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(answer)
    await cachedGet('/api/test-kept', 60_000, undefined, true)
    await api.simulateBucketShares({ shares: [] }, 'default')
    await cachedGet('/api/test-kept', 60_000, undefined, true)
    expect(fetchMock).toHaveBeenCalledTimes(2)
    await api.removeGoal('x')
    await cachedGet('/api/test-kept', 60_000, undefined, true)
    expect(fetchMock).toHaveBeenCalledTimes(4)
    fetchMock.mockRestore()
  })

  it('cachedGet ให้ผลลัพธ์จาก cache เมื่อเรียกซ้ำและ invalidateApiCache เคลียร์ค่า', async () => {
    const fetchMock = mockFetchOnce({ jsonBody: { value: 42 } })
    const res1 = await cachedGet<{ value: number }>('/api/test-cache', 60_000, undefined, true)
    expect(res1.value).toBe(42)
    expect(fetchMock).toHaveBeenCalledTimes(1)

    // Call again, should hit cache without calling fetch
    const res2 = await cachedGet<{ value: number }>('/api/test-cache', 60_000, undefined, true)
    expect(res2.value).toBe(42)
    expect(fetchMock).toHaveBeenCalledTimes(1)

    // Invalidate and call again, should fetch
    invalidateApiCache('/api/test-cache')
    await cachedGet<{ value: number }>('/api/test-cache', 60_000, undefined, true)
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })

  it('prefetchEquityTicker เรียก getEquityDetail และ getEquityNews ล่วงหน้า', async () => {
    const fetchMock = mockFetchOnce({ jsonBody: {} })
    api.prefetchEquityTicker('NVDA')
    // Wait for async dispatch
    await Promise.resolve()
    expect(fetchMock).toHaveBeenCalled()
  })

  it('getRoundtableSession ส่ง check_drift=false เฉพาะเมื่อระบุ checkDrift: false', async () => {
    const fetchMock = mockFetchOnce({ jsonBody: { session: { session_id: 'rt_1' }, turns: [] } })
    await api.getRoundtableSession('rt_1', { checkDrift: false })
    expect((fetchMock.mock.calls[0] as [string])[0]).toBe('/api/roundtable/sessions/rt_1?check_drift=false')

    const fetchMock2 = mockFetchOnce({ jsonBody: { session: { session_id: 'rt_1' }, turns: [] } })
    await api.getRoundtableSession('rt_1')
    expect((fetchMock2.mock.calls[0] as [string])[0]).toBe('/api/roundtable/sessions/rt_1')
  })
})
