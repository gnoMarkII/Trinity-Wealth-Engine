import * as THREE from 'three'
import type { OHLCVCandleDTO, RoundtableStanceType } from '../../api/types'
import { ROOM_LAYOUT, WORKSTATION_SLOTS, getCouncilSeatTransform } from './roundtableChoreography'
import {
  buildBookcase,
  buildCalculatorCabinet,
  buildChair,
  buildCouncilRug,
  buildCouncilTable,
  buildDuelRug,
  buildGuruDesk,
  buildLectern,
  buildLounge,
  buildOwnerCorner,
  buildPlant,
  type StageLamp,
} from './roundtableFurniture'
import { buildCentralHologramProjector, type RobloxHologramHandle } from './roundtableHologram'
import { buildSkyline } from './roundtableSkyline'
import { LEATHER, LEATHER_GREEN, createStageKit, type StageKit } from './stageKit'
import { STAGE_LIGHTING, type LightingThemeMode } from './stageLighting'
import { mergeStaticMeshes } from './stageMeshMerge'

export interface WallboardState {
  primaryTicker?: string | null
  finalRating?: RoundtableStanceType | string | null
  activeStageLabel?: string
  stancesBySpeaker: Record<string, RoundtableStanceType>
  candles?: OHLCVCandleDTO[] | null
}

export interface RobloxRoomHandle {
  group: THREE.Group
  floorMesh: THREE.Mesh
  hologram: RobloxHologramHandle
  /** Invisible hit volumes for hover & click (desks, hologram and its candles) */
  pickTargets: THREE.Object3D[]
  /** Eases the stage spotlight onto a character, or fades it out when `at` is null */
  updateSpeakerSpot: (at: THREE.Vector3 | null, dt: number, reducedMotion: boolean) => void
  applyLightingTheme: (mode: LightingThemeMode) => void
  updateWallboards: (state: WallboardState) => void
  animateRoomEffects: (
    elapsedSec: number,
    isCrossfire: boolean,
    isSandboxMathActive: boolean,
    reducedMotion: boolean,
    voiceEnergy?: number,
  ) => void
  dispose: () => void
}

const FLOOR_W = 28
const FLOOR_D = 20
const WALL_X = -13.8
const WALL_Z = -9.8
const WALL_H = 4.7
const SILL = 0.72

function buildFloor(kit: StageKit, group: THREE.Group): THREE.Mesh {
  const tones = ['#7d5a3c', '#866144', '#725036', '#8b6748', '#785539', '#815d40']
  const map = kit.texture(
    2048,
    2048,
    (ctx, w, h) => {
      const rows = 16
      const plank = h / rows
      for (let row = 0; row < rows; row += 1) {
        let x = -kit.rnd() * 500
        while (x < w) {
          const length = 380 + kit.rnd() * 420
          const tone = tones[Math.floor(kit.rnd() * tones.length)]!
          kit.drawGrain(ctx, [x, row * plank, length, plank], tone, '#4a2c16', 26)
          ctx.fillStyle = 'rgba(48, 27, 13, 0.55)'
          ctx.fillRect(x, row * plank, 2.5, plank)
          x += length
        }
        ctx.fillStyle = 'rgba(48, 27, 13, 0.5)'
        ctx.fillRect(0, row * plank, w, 2.5)
      }
    },
    [3.8, 2.7],
  )
  const floor = kit.add(
    group,
    new THREE.PlaneGeometry(FLOOR_W, FLOOR_D),
    kit.printed(map, 0.5),
    [0, 0, 0],
    [-Math.PI / 2, 0, 0],
  )
  floor.castShadow = false
  // Drawn last inside the room: furniture and rugs already cover much of it
  floor.renderOrder = 1
  kit.box(group, [FLOOR_W, 0.35, FLOOR_D], kit.wood('walnut'), [0, -0.18, 0])
  return floor
}

/** Panelled walls with real window openings, so the sun draws window shapes on the floor */
function buildWalls(kit: StageKit, group: THREE.Group): void {
  const panel = kit.paint('#3f5546', 0.8)
  const plaster = kit.paint('#dfd0b2', 1)
  const frame = kit.paint('#e9dcc3', 0.95)
  const walnut = kit.wood('walnut')
  const thick = 0.3

  // Left wall: four bays of windows from sill to beam
  const left = WALL_X - thick / 2
  kit.box(group, [thick, SILL, FLOOR_D], panel, [left, SILL / 2, 0])
  kit.box(group, [0.46, 0.09, FLOOR_D], walnut, [left, SILL + 0.03, 0])
  kit.box(group, [0.33, 0.5, FLOOR_D], plaster, [left, WALL_H - 0.25, 0])
  const bays = 4
  const bay = FLOOR_D / bays
  for (let i = 0; i <= bays; i += 1) {
    const inset = i === 0 ? 0.36 : i === bays ? -0.36 : 0
    kit.box(group, [0.27, WALL_H - 0.02, 0.72], plaster, [
      left,
      WALL_H / 2,
      -FLOOR_D / 2 + i * bay + inset,
    ])
  }
  for (let i = 0; i < bays; i += 1) {
    const z = -FLOOR_D / 2 + (i + 0.5) * bay
    for (const dz of [-0.7, 0.7]) {
      kit.box(group, [0.07, WALL_H - 1.2, 0.055], frame, [WALL_X - 0.12, 2.45, z + dz])
    }
    kit.box(group, [0.07, 0.055, bay - 0.72], frame, [WALL_X - 0.12, 3.15, z])
  }

  // Back wall: three windows with bookcases standing between them
  const back = WALL_Z - thick / 2
  const openings = [
    [-13.1, -6.4],
    [-3.1, 3.1],
    [9.1, 13],
  ] as const
  kit.box(group, [FLOOR_W, SILL, thick], panel, [0, SILL / 2, back])
  kit.box(group, [FLOOR_W, 0.09, 0.46], walnut, [0, SILL + 0.03, back])
  kit.box(group, [FLOOR_W, 0.5, 0.33], plaster, [0, WALL_H - 0.25, back])
  kit.box(group, [FLOOR_W, 0.16, 0.26], walnut, [0, WALL_H, WALL_Z])
  kit.box(group, [0.26, 0.16, FLOOR_D], walnut, [WALL_X, WALL_H, 0])
  let from = -FLOOR_W / 2
  for (const [a, b] of [...openings, [FLOOR_W / 2, FLOOR_W / 2] as const]) {
    kit.box(group, [a - from, WALL_H - 0.03, 0.27], plaster, [(a + from) / 2, WALL_H / 2, back])
    from = b
  }
  for (const [a, b] of openings) {
    const panes = Math.round((b - a) / 1.5)
    for (let i = 1; i < panes; i += 1) {
      kit.box(group, [0.055, WALL_H - 1.2, 0.07], frame, [a + ((b - a) * i) / panes, 2.45, back])
    }
    kit.box(group, [b - a, 0.055, 0.07], frame, [(a + b) / 2, 3.15, back])
  }
}

/** Builds the old investment house on top of a tower: furniture, city view, clouds and lights */
export function buildRobloxTycoonRoom(maxAnisotropy = 8): RobloxRoomHandle {
  const group = new THREE.Group()
  group.name = 'trinity_roblox_room'
  const kit = createStageKit(maxAnisotropy)
  const council = ROOM_LAYOUT.councilCenter
  const duel = ROOM_LAYOUT.duelPadCenter

  const hemi = new THREE.HemisphereLight()
  const sun = new THREE.DirectionalLight()
  sun.castShadow = true
  sun.shadow.mapSize.set(2048, 2048)
  sun.shadow.bias = -0.0004
  sun.shadow.normalBias = 0.03
  Object.assign(sun.shadow.camera, { left: -14, right: 14, top: 14, bottom: -14, near: 1, far: 50 })
  const fill = new THREE.DirectionalLight()
  fill.position.set(12, 10, 16)
  // Warm spotlight that follows whoever has the floor
  const speakerSpot = new THREE.SpotLight('#fff0cf', 0, 12, 0.2, 0.8, 1.4)
  speakerSpot.position.set(0, 7, 1.6)
  group.add(hemi, sun, fill, speakerSpot, speakerSpot.target)

  const skyline = buildSkyline(kit, FLOOR_W, FLOOR_D)
  group.add(skyline.group)

  const floorMesh = buildFloor(kit, group)
  buildWalls(kit, group)
  for (const x of [-4.75, 4.6, 7.4]) buildBookcase(kit, group, x, WALL_Z + 0.32, 2.6)

  // Council table with the live price chart rising from its centre
  buildCouncilRug(kit, group, council)
  buildCouncilTable(kit, group, council, ROOM_LAYOUT.councilAngles)
  ROOM_LAYOUT.councilAngles.forEach((_, i) => {
    const { pos, rotY } = getCouncilSeatTransform(i)
    buildChair(kit, group, pos.x, pos.z, rotY + kit.jit(0.1), i % 2 ? LEATHER : LEATHER_GREEN)
  })
  const hologram = buildCentralHologramProjector()
  hologram.group.position.set(council.x, 0, council.z)
  group.add(hologram.group)

  // Debate rug; its ring lights up only while two gurus face each other
  buildDuelRug(kit, group, duel)
  const duelRingMat = new THREE.MeshBasicMaterial({
    color: '#ff8a4c',
    transparent: true,
    opacity: 0,
    depthWrite: false,
  })
  const duelRing = new THREE.Mesh(new THREE.RingGeometry(1.32, 1.42, 56), duelRingMat)
  duelRing.rotation.x = -Math.PI / 2
  duelRing.position.set(duel.x, 0.03, duel.z)
  duelRing.visible = false
  group.add(duelRing)

  buildLectern(kit, group)
  buildOwnerCorner(kit, group, ROOM_LAYOUT.ceoRoomCenter, ROOM_LAYOUT.userCeoSeatPos)

  const lamps: StageLamp[] = buildLounge(kit, group, ROOM_LAYOUT.loungeSeatSlots)
  const turning: THREE.Object3D[] = []
  const pickTargets: THREE.Object3D[] = [...hologram.pickTargets]
  for (const [speakerId, slot] of Object.entries(WORKSTATION_SLOTS)) {
    const unit = kit.group(group, slot.deskPos.x, 0, slot.deskPos.z, slot.rotY)
    lamps.push(...buildGuruDesk(kit, unit, speakerId, turning))

    // Invisible hit volume so the whole desk reacts to the pointer as one object
    const deskHit = new THREE.Mesh(
      new THREE.BoxGeometry(2.35, 1.2, 1.15),
      new THREE.MeshBasicMaterial({ visible: false }),
    )
    deskHit.position.set(0, 0.6, 0.04)
    deskHit.userData = { workstationSpeakerId: speakerId }
    unit.add(deskHit)
    pickTargets.push(deskHit)
  }

  const calculator = buildCalculatorCabinet(kit, group, ROOM_LAYOUT.quantRackPos)
  for (const gear of calculator.gears) mergeStaticMeshes(gear)

  for (const [x, z, scale] of [
    [-12.7, -8.9, 1.25],
    [-12.7, 1.6, 1.1],
    [2.7, -9, 1],
    [12.9, -8.8, 1.3],
    [12.7, 2.2, 1.15],
  ] as const) {
    buildPlant(kit, group, x, z, scale)
  }

  // Everything that never moves is baked into one mesh per material; moving parts stay separate
  mergeStaticMeshes(
    group,
    new Set<THREE.Object3D>([
      skyline.group,
      hologram.group,
      floorMesh,
      ...turning,
      ...calculator.gears,
      ...calculator.bulbs,
    ]),
    new Set(),
    new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.75 }),
  )

  let sunIntensity = 0

  const applyLightingTheme = (mode: LightingThemeMode) => {
    const theme = STAGE_LIGHTING[mode]
    hemi.color.set(theme.hemi.sky)
    hemi.groundColor.set(theme.hemi.ground)
    hemi.intensity = theme.hemi.intensity
    sun.color.set(theme.sun.color)
    sun.position.set(...theme.sun.from)
    sunIntensity = theme.sun.intensity
    sun.intensity = sunIntensity
    fill.color.set(theme.fill.color)
    fill.intensity = theme.fill.intensity
    for (const lamp of lamps) lamp.light.intensity = lamp.strength * theme.lamps
    skyline.applyTheme(theme)
  }
  applyLightingTheme('day')

  const updateWallboards = (state: WallboardState) => {
    hologram.updateState({
      primaryTicker: state.primaryTicker,
      activeStageLabel: state.activeStageLabel,
      finalRating: state.finalRating,
      stancesBySpeaker: state.stancesBySpeaker,
      candles: state.candles,
    })
  }

  const animateRoomEffects = (
    elapsedSec: number,
    isCrossfire: boolean,
    isSandboxMathActive: boolean,
    reducedMotion: boolean,
    voiceEnergy = 0,
  ) => {
    hologram.animate(elapsedSec, isCrossfire, isSandboxMathActive, reducedMotion, voiceEnergy)

    duelRing.visible = isCrossfire
    if (isCrossfire) {
      duelRingMat.opacity = reducedMotion ? 0.8 : 0.6 + Math.sin(elapsedSec * 6) * 0.25
      duelRing.scale.setScalar(reducedMotion ? 1 : 1 + Math.sin(elapsedSec * 5) * 0.03)
    }

    // The calculator's bulbs run in sequence while it works, and rest at a faint glow
    calculator.bulbs.forEach((bulb, i) => {
      const lit = isSandboxMathActive && (reducedMotion || Math.sin(elapsedSec * 9 - i * 1.1) > 0)
      ;(bulb.material as THREE.MeshStandardMaterial).emissiveIntensity = lit ? 2 : 0.15
    })
    if (reducedMotion) return

    if (isSandboxMathActive) {
      calculator.gears.forEach((gear, i) => {
        gear.rotation.z = elapsedSec * (i ? -2.1 : 1.6)
      })
    }
    for (const thing of turning) thing.rotation.y = elapsedSec * 0.18
    skyline.drift(elapsedSec)
    // A passing cloud softens the sun a little
    sun.intensity = sunIntensity * (0.94 + 0.06 * Math.sin(elapsedSec * 0.26))
  }

  const updateSpeakerSpot = (at: THREE.Vector3 | null, dt: number, reducedMotion: boolean) => {
    const alpha = reducedMotion ? 1 : Math.min(1, dt * 5)
    speakerSpot.intensity = THREE.MathUtils.lerp(speakerSpot.intensity, at ? 45 : 0, alpha)
    if (!at) return
    speakerSpot.target.position.lerp(at, alpha)
    speakerSpot.position.set(
      speakerSpot.target.position.x + 0.5,
      7,
      speakerSpot.target.position.z + 1.1,
    )
  }

  const dispose = () => {
    hologram.dispose()
    sun.dispose()
    kit.disposeTextures()
    group.traverse((obj) => {
      const mesh = obj as THREE.Mesh
      if (mesh.geometry) mesh.geometry.dispose()
      if ((mesh as THREE.InstancedMesh).isInstancedMesh) (mesh as THREE.InstancedMesh).dispose()
      const m = mesh.material
      if (Array.isArray(m)) m.forEach((x) => x.dispose())
      else if (m) m.dispose()
    })
  }

  return {
    group,
    floorMesh,
    hologram,
    pickTargets,
    updateSpeakerSpot,
    applyLightingTheme,
    updateWallboards,
    animateRoomEffects,
    dispose,
  }
}
