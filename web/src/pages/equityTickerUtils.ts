export function normalizeTicker(sym: string): string {
  return sym.trim().toUpperCase().replace(/\.(BK|TH)$/i, '')
}
