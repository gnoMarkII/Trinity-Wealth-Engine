export function getErrorMessage(err: unknown, fallback = 'เกิดข้อผิดพลาด'): string {
  if (err instanceof Error && err.message) {
    return err.message
  }
  if (typeof err === 'object' && err !== null && 'message' in err) {
    const msg = (err as { message?: unknown }).message
    if (typeof msg === 'string' && msg.trim()) {
      return msg
    }
  }
  if (typeof err === 'string' && err.trim()) {
    return err
  }
  return fallback
}
