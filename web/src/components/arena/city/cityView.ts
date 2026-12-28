export type ArenaView = 'city' | 'plain'

const KEY = 'arena-view'

const matches = (query: string): boolean => typeof window.matchMedia === 'function' && window.matchMedia(query).matches

export const prefersLessMotion = (): boolean => matches('(prefers-reduced-motion: reduce)')

export function canDrawCity(): boolean {
  if (typeof ResizeObserver === 'undefined' || typeof IntersectionObserver === 'undefined') return false
  try {
    // Three.js draws with WebGL 2 only
    const gl = document.createElement('canvas').getContext('webgl2')
    gl?.getExtension('WEBGL_lose_context')?.loseContext()
    return gl != null
  } catch {
    return false
  }
}

/** The last choice on this device, or the city where it is likely to run well. */
export function firstView(): ArenaView {
  if (!canDrawCity()) return 'plain'
  try {
    const saved = window.localStorage.getItem(KEY)
    if (saved === 'city' || saved === 'plain') return saved
  } catch {
    // Storage can be blocked; the default below still works
  }
  return matches('(min-width: 768px)') && !prefersLessMotion() ? 'city' : 'plain'
}

export function rememberView(view: ArenaView): void {
  try {
    window.localStorage.setItem(KEY, view)
  } catch {
    // Only the preference is lost
  }
}
