export type MacroFontScale = 'compact' | 'normal' | 'comfortable' | 'large' | 'xl'

export interface MacroFontScaleOption {
  key: MacroFontScale
  label: string
  percentLabel: string
}

export const MACRO_FONT_SCALE_STORAGE_KEY = 'macro_font_scale'
export const DEFAULT_MACRO_FONT_SCALE: MacroFontScale = 'comfortable'

export const MACRO_FONT_SCALES: readonly MacroFontScaleOption[] = [
  { key: 'compact', label: 'เล็ก', percentLabel: '92%' },
  { key: 'normal', label: 'ปกติ', percentLabel: '100%' },
  { key: 'comfortable', label: 'อ่านสบาย', percentLabel: '112%' },
  { key: 'large', label: 'ใหญ่', percentLabel: '124%' },
  { key: 'xl', label: 'ใหญ่มาก', percentLabel: '134%' },
] as const

const VALID_SCALES = new Set<string>(MACRO_FONT_SCALES.map((s) => s.key))

export function readInitialMacroFontScale(): MacroFontScale {
  try {
    const saved = window.localStorage.getItem(MACRO_FONT_SCALE_STORAGE_KEY)
    if (saved && VALID_SCALES.has(saved)) {
      return saved as MacroFontScale
    }
  } catch {
    // ignore storage restrictions
  }
  return DEFAULT_MACRO_FONT_SCALE
}

export function saveMacroFontScale(scale: MacroFontScale): void {
  try {
    window.localStorage.setItem(MACRO_FONT_SCALE_STORAGE_KEY, scale)
  } catch {
    // ignore storage restrictions
  }
}

export function getMacroFontScaleOption(scale: MacroFontScale): MacroFontScaleOption {
  return MACRO_FONT_SCALES.find((s) => s.key === scale) ?? MACRO_FONT_SCALES[2]!
}

export function stepMacroFontScale(current: MacroFontScale, delta: -1 | 1): MacroFontScale {
  const idx = MACRO_FONT_SCALES.findIndex((s) => s.key === current)
  const safeIdx = idx === -1 ? 2 : idx
  const nextIdx = Math.max(0, Math.min(MACRO_FONT_SCALES.length - 1, safeIdx + delta))
  return MACRO_FONT_SCALES[nextIdx]?.key ?? DEFAULT_MACRO_FONT_SCALE
}
