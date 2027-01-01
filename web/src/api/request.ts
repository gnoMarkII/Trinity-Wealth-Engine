// How every request is sent: session, errors and the short memory of earlier answers.
export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

export let unauthorizedHandler: (() => void) | null = null

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  unauthorizedHandler = handler
}

interface CacheEntry<T = unknown> {
  data: T
  timestamp: number
  ttlMs: number
}

export const apiCache = new Map<string, CacheEntry>()

export const inFlightGet = new Map<string, Promise<unknown>>()

const isTestMode =
  typeof import.meta !== 'undefined' && import.meta.env?.MODE === 'test'

export function invalidateApiCache(pathPrefix?: string): void {
  if (!pathPrefix) {
    apiCache.clear()
    return
  }
  for (const key of apiCache.keys()) {
    if (key.startsWith(pathPrefix)) {
      apiCache.delete(key)
    }
  }
}

export async function cachedGet<T>(
  path: string,
  ttlMs: number = 45_000,
  init?: RequestInit,
  forceCacheInTest = false
): Promise<T> {
  if ((isTestMode && !forceCacheInTest) || init?.cache === 'no-store') {
    return request<T>(path, init)
  }

  const now = Date.now()
  const hit = apiCache.get(path)
  if (hit && now - hit.timestamp < hit.ttlMs) {
    return hit.data as T
  }

  if (!init?.signal) {
    const existing = inFlightGet.get(path)
    if (existing) {
      return existing as Promise<T>
    }
  }

  const promise = request<T>(path, init)
    .then((data) => {
      apiCache.set(path, { data, timestamp: Date.now(), ttlMs })
      return data
    })
    .finally(() => {
      inFlightGet.delete(path)
    })

  if (!init?.signal) {
    inFlightGet.set(path, promise)
  }
  return promise
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const method = (init?.method ?? 'GET').toUpperCase()
  let res: Response
  try {
    res = await fetch(path, {
      ...init,
      credentials: 'include',
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers ?? {}),
      },
    })
  } catch (err) {
    // fetch reports an unreachable server as a TypeError; a cancelled request is not one
    if (err instanceof TypeError) {
      throw new Error('ติดต่อเซิร์ฟเวอร์ไม่ได้ กรุณาตรวจว่าระบบหลังบ้านเปิดอยู่ แล้วลองใหม่', { cause: err })
    }
    throw err
  }
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = body.detail ?? detail
    } catch {
      // ignore — ไม่มี JSON body
    }
    if (res.status === 401 && path !== '/api/auth/login') {
      unauthorizedHandler?.()
    }
    throw new ApiError(res.status, detail)
  }
  // Trying something out stores nothing, so what was read before is still right.
  if (method !== 'GET' && !/\/simulate(\?|$)/.test(path)) {
    invalidateApiCache()
  }
  // An order that was only taken in (202) has no body either
  if (res.status === 204 || res.headers?.get('content-length') === '0') return undefined as T
  return (await res.json()) as T
}
