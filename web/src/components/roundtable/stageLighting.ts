import * as THREE from 'three'

export type LightingThemeMode = 'day' | 'evening' | 'night'

export interface StageLightingTheme {
  label: string
  exposure: number
  /** Glow used by the optional high-quality mode */
  glow: number
  sky: { zenith: string; horizon: string }
  /** Starts beyond the farthest camera distance plus the room, so only the city fades */
  fog: { near: number; far: number }
  reflection: { ceiling: string; wall: string; floor: string; intensity: number }
  hemi: { sky: string; ground: string; intensity: number }
  sun: { color: string; intensity: number; from: [number, number, number]; halo: number }
  fill: { color: string; intensity: number }
  /** How strongly desk and floor lamps burn, 0..1 */
  lamps: number
  /** How strongly the windows of the city glow */
  cityLights: number
  cloud: { color: string; glow: string; glowIntensity: number }
}

export const STAGE_LIGHTING: Record<LightingThemeMode, StageLightingTheme> = {
  day: {
    label: 'ยามสาย',
    exposure: 1.04,
    glow: 0.03,
    sky: { zenith: '#5f9fd0', horizon: '#cfe1ea' },
    fog: { near: 58, far: 170 },
    reflection: { ceiling: '#dfe9f0', wall: '#d9c9aa', floor: '#6b4a30', intensity: 0.5 },
    hemi: { sky: '#fff1da', ground: '#6b4326', intensity: 1 },
    sun: { color: '#ffd9a8', intensity: 4.2, from: [-19, 11.5, 3.5], halo: 0.25 },
    fill: { color: '#cfe0ee', intensity: 0.6 },
    lamps: 0.25,
    cityLights: 0,
    cloud: { color: '#e9edf0', glow: '#dfe9f2', glowIntensity: 0.34 },
  },
  evening: {
    label: 'ยามเย็น',
    exposure: 0.98,
    glow: 0.12,
    sky: { zenith: '#4f5f93', horizon: '#f2b48a' },
    fog: { near: 54, far: 160 },
    reflection: { ceiling: '#b9a3a8', wall: '#d8a578', floor: '#5a3724', intensity: 0.45 },
    hemi: { sky: '#ffd2ad', ground: '#4d2f22', intensity: 0.75 },
    sun: { color: '#ffab6e', intensity: 3.8, from: [-20, 7.2, 4.5], halo: 0.75 },
    fill: { color: '#a9b4dc', intensity: 0.55 },
    lamps: 0.7,
    cityLights: 0.55,
    cloud: { color: '#f3c3a6', glow: '#d98a7c', glowIntensity: 0.3 },
  },
  night: {
    label: 'กลางคืน',
    exposure: 1.05,
    glow: 0.26,
    sky: { zenith: '#0b1330', horizon: '#33405f' },
    fog: { near: 52, far: 165 },
    reflection: { ceiling: '#2c3550', wall: '#6d5238', floor: '#2c1c12', intensity: 0.45 },
    hemi: { sky: '#ffcf9a', ground: '#3b2418', intensity: 0.72 },
    sun: { color: '#9fb6e8', intensity: 0.75, from: [-17, 14, 2], halo: 0 },
    fill: { color: '#ffd7a6', intensity: 0.75 },
    lamps: 1,
    cityLights: 1.25,
    cloud: { color: '#5d6a8c', glow: '#2c3757', glowIntensity: 0.55 },
  },
}

export const LIGHTING_MODES = Object.keys(STAGE_LIGHTING) as LightingThemeMode[]

export function nextLightingMode(mode: LightingThemeMode): LightingThemeMode {
  return LIGHTING_MODES[(LIGHTING_MODES.indexOf(mode) + 1) % LIGHTING_MODES.length]!
}

/** Soft room colours for brass, lacquer and glass to reflect */
function createReflectionMap(
  renderer: THREE.WebGLRenderer,
  { reflection, sun }: StageLightingTheme,
): THREE.WebGLRenderTarget | null {
  try {
    const canvas = document.createElement('canvas')
    canvas.width = 128
    canvas.height = 64
    const ctx = canvas.getContext('2d')
    if (!ctx) return null
    const grad = ctx.createLinearGradient(0, 0, 0, 64)
    grad.addColorStop(0, reflection.ceiling)
    grad.addColorStop(0.4, reflection.ceiling)
    grad.addColorStop(0.52, reflection.wall)
    grad.addColorStop(0.62, reflection.floor)
    grad.addColorStop(1, reflection.floor)
    ctx.fillStyle = grad
    ctx.fillRect(0, 0, 128, 64)
    ctx.fillStyle = sun.color
    for (const x of [18, 34, 50]) ctx.fillRect(x, 16, 10, 14)

    const map = new THREE.CanvasTexture(canvas)
    map.mapping = THREE.EquirectangularReflectionMapping
    map.colorSpace = THREE.SRGBColorSpace
    const pmrem = new THREE.PMREMGenerator(renderer)
    const target = pmrem.fromEquirectangular(map)
    map.dispose()
    pmrem.dispose()
    return target
  } catch {
    return null
  }
}

/** Sets the haze, exposure and reflections of the whole stage; the caller owns the returned target */
export function applyStageAtmosphere(
  scene: THREE.Scene,
  renderer: THREE.WebGLRenderer,
  mode: LightingThemeMode,
): THREE.WebGLRenderTarget | null {
  const theme = STAGE_LIGHTING[mode]
  scene.background = new THREE.Color(theme.sky.horizon)
  scene.fog = new THREE.Fog(theme.sky.horizon, theme.fog.near, theme.fog.far)
  renderer.toneMappingExposure = theme.exposure
  const target = createReflectionMap(renderer, theme)
  scene.environment = target?.texture ?? null
  scene.environmentIntensity = theme.reflection.intensity
  return target
}
