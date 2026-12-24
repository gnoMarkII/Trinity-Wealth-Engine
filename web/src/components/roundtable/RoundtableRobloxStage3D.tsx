import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { api } from '../../api/client'
import type {
  OHLCVCandleDTO,
  RoundtableStanceType,
  RoundtableTurnDTO,
} from '../../api/types'
import { getOrderedSeatIds, getSpeakerMeta, stanceBadgeClass, type SpeakerVisualMeta } from './personas'
import type { GuruPersonaDTO } from '../../api/types'
import {
  ALL_STAGE_CHARACTER_IDS,
  ROOM_LAYOUT,
  ROUNDTABLE_STEPPER_STEPS,
  computeObstacleAwareStep,
  WORKSTATION_SLOTS,
  computeRoundtableChoreography,
  type ChoreographyOutput,
  type Vec3,
} from './roundtableChoreography'
import {
  animateRobloxR6Avatar,
  createRobloxR6Avatar,
  disposeRobloxR6Avatar,
  type RobloxR6AvatarHandle,
} from './roundtableRobloxAvatars'
import { HEADER_Y } from './roundtableHologram'
import { buildRobloxTycoonRoom, type RobloxRoomHandle } from './roundtableRobloxRoom'
import {
  NO_INSETS,
  arrangeLabelPair,
  clampLabelPosition,
  fitViewToPoints,
  measureStageInsets,
  normalizeInsets,
  orbitAzimuthLimits,
  pickClearView,
  viewDistance,
  type StageInsets,
  type StageObstacle,
  type StageView,
} from './stageCamera'
import {
  STAGE_LIGHTING,
  applyStageAtmosphere,
  nextLightingMode,
  type LightingThemeMode,
} from './stageLighting'
import { describeBar, pickKey, resolvePick, type StagePick } from './stagePicking'
import type { StagePostFx } from './stagePostFx'
import {
  CompactLayoutIcon,
  ExpandIcon,
  PauseIcon,
  PlayIcon,
  SlidersIcon,
  SunIcon,
  VolumeOffIcon,
  VolumeOnIcon,
} from '../ui/AppIcons'

export interface RoundtableRobloxStage3DProps {
  personas?: GuruPersonaDTO[]
  turns: RoundtableTurnDTO[]
  prioritizedSpeakers: string[]
  activeTurnId?: string | null
  activeSpeakerId: string | null
  thinkingSpeakerId: string | null
  isStreaming?: boolean
  thinkingStage?: string | null
  mutedSpeakers: Set<string>
  primaryTicker?: string | null
  finalRating?: RoundtableStanceType | string | null
  hasRecentSandboxMath?: boolean
  voiceEnabled?: boolean
  getVoiceEnergy?: () => number
  showContextGuide?: boolean
  isExpanded?: boolean
  fullViewport?: boolean
  onToggleExpanded?: () => void
  onToggleVoiceEnabled?: (next: boolean) => void
  onToggleContextGuide?: () => void
  onToggleMute: (speakerId: string) => void
  onMentionSpeaker?: (speakerId: string) => void
  onInspectSpeaker?: (speakerId: string) => void
  onCustomizeSpeaker?: (speakerId: string) => void
  onSwitchTo2D?: () => void
}

type CameraPresetMode = 'overview' | 'council' | 'follow'

function canUseWebGL(): boolean {
  if (typeof window === 'undefined' || typeof document === 'undefined') return false
  // Vitest jsdom mocks getContext or lacks real WebGL shaders
  if (typeof navigator !== 'undefined' && /jsdom/i.test(navigator.userAgent)) return false
  try {
    const testCanvas = document.createElement('canvas')
    // Three.js draws with WebGL 2 only, so an older context must fall back to the 2D view
    const gl = testCanvas.getContext('webgl2')
    gl?.getExtension('WEBGL_lose_context')?.loseContext()
    return Boolean(gl)
  } catch {
    return false
  }
}

function wrapAngleDelta(current: number, target: number): number {
  let diff = (target - current) % (Math.PI * 2)
  if (diff > Math.PI) diff -= Math.PI * 2
  if (diff < -Math.PI) diff += Math.PI * 2
  return diff
}

const HIGH_QUALITY_STORAGE_KEY = 'trinity_rt_stage_high_quality'
const CAMERA_FOV = 38
// Small windows need a long shot; this still keeps the camera inside the sky dome
const MAX_CAMERA_DISTANCE = 44
// Just inside the left and back window walls
const WALL_X = -13.2
const WALL_Z = -9.2
const OVERVIEW_DIRECTION: Vec3 = { x: 0.42, y: 0.62, z: 1 }
const NARROW_OVERVIEW_DIRECTION: Vec3 = { x: 1, y: 0.95, z: 0.2 }
// Side angles to try around whoever is speaking, favourite first
const SPEAKER_ANGLES = [0.55, -0.55, 0.95, -0.95, 0.15, 1.35, -1.35]
// Things tall enough to hide a person: the hologram column, the calculator cabinet and the boards
const TALL_FURNITURE: StageObstacle[] = [
  { x: ROOM_LAYOUT.councilCenter.x, z: ROOM_LAYOUT.councilCenter.z, radius: 1.1, height: 2.6 },
  { x: ROOM_LAYOUT.quantRackPos.x, z: ROOM_LAYOUT.quantRackPos.z, radius: 0.75, height: 2.3 },
  { x: -1.8, z: 5.2, radius: 0.85, height: 2 },
  { x: 6.9, z: 5.2, radius: 0.9, height: 2 },
  { x: 10.7, z: 3.15, radius: 0.9, height: 2 },
]
const COUNCIL_DIRECTION: Vec3 = { x: 0.62, y: 0.56, z: 1 }

function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  )
}

function readHighQualityPreference(): boolean {
  try {
    return window.localStorage.getItem(HIGH_QUALITY_STORAGE_KEY) === '1'
  } catch {
    return false
  }
}

interface StageBubble {
  el: HTMLDivElement
  label: { x: number; y: number }
  size: { width: number; height: number }
}

function placeLabel(el: HTMLDivElement, at: { x: number; y: number }): void {
  el.style.transform = `translate3d(${at.x.toFixed(1)}px, ${at.y.toFixed(1)}px, 0) translate(-50%, -100%)`
}

function characterBox(at: Vec3, halfWidth = 0.55, height = 2.35): Vec3[] {
  return [
    { x: at.x - halfWidth, y: 0, z: at.z },
    { x: at.x + halfWidth, y: 0, z: at.z },
    { x: at.x, y: height, z: at.z - halfWidth },
    { x: at.x, y: height, z: at.z + halfWidth },
  ]
}

function councilPoints(): Vec3[] {
  const { councilCenter: c, councilSeatRadius: radius } = ROOM_LAYOUT
  const ring = radius + 0.45
  const points: Vec3[] = [{ x: c.x, y: HEADER_Y + 0.3, z: c.z }]
  for (let i = 0; i < 8; i += 1) {
    const a = (i * Math.PI) / 4
    const x = c.x + Math.cos(a) * ring
    const z = c.z + Math.sin(a) * ring
    points.push({ x, y: 0, z }, { x, y: 2.1, z })
  }
  return points
}

/** Works out where the camera should be for the chosen mode, inside the space HUD panels leave free */
function computeStageView(
  mode: CameraPresetMode,
  focusSpeakerId: string | null,
  choreography: ChoreographyOutput,
  width: number,
  height: number,
  insets: StageInsets,
): StageView {
  const freeW = (width - insets.left - insets.right) / width
  const freeH = (height - insets.top - insets.bottom) / height
  const fit = (points: Vec3[], direction: Vec3, minDistance: number) =>
    fitViewToPoints(points, direction, CAMERA_FOV, width / height, freeW, freeH, minDistance)

  const followId = mode === 'follow' ? choreography.spotlightSpeakerId : null
  const person = choreography.targetsById[focusSpeakerId ?? followId ?? '']
  if (person) {
    // Look at the face from a slight side angle, high enough to clear desks and the table rim
    const box = characterBox(person.targetPos, 0.75, 2.2)
    const minDistance = focusSpeakerId ? 4.2 : 7.5
    const others = Object.values(choreography.targetsById)
      .filter((t) => t.speakerId !== person.speakerId)
      .map((t) => ({ x: t.targetPos.x, z: t.targetPos.z, radius: 0.55, height: 2.2 }))
    return pickClearView(
      person.targetPos,
      [...others, ...TALL_FURNITURE],
      SPEAKER_ANGLES.flatMap((offset) =>
        (focusSpeakerId ? [0.34, 0.6] : [0.5, 0.75, 1.05]).map((lift) => {
          const yaw = person.targetRotY + offset
          return fit(box, { x: Math.sin(yaw), y: lift, z: Math.cos(yaw) }, minDistance)
        }),
      ),
      { fovDeg: CAMERA_FOV, aspect: width / height, freeW, freeH, wallX: WALL_X, wallZ: WALL_Z },
    )
  }
  if (mode === 'council') {
    // Duelists stand just off the ring, so whoever is near the table counts too
    const { x, z } = ROOM_LAYOUT.councilCenter
    const nearby = Object.values(choreography.targetsById)
      .filter((t) => Math.hypot(t.targetPos.x - x, t.targetPos.z - z) < 4.2)
      .flatMap((t) => characterBox(t.targetPos))
    return fit([...councilPoints(), ...nearby], COUNCIL_DIRECTION, 6)
  }

  const everyone = Object.values(choreography.targetsById).flatMap((t) => {
    const slot = WORKSTATION_SLOTS[t.speakerId]
    const atDesk = slot && t.targetPos.x === slot.chairPos.x && t.targetPos.z === slot.chairPos.z
    const body = characterBox(t.targetPos, atDesk ? 0.55 : 1.15)
    return atDesk ? [...body, ...characterBox(slot.deskPos, 1.25, 1.2)] : body
  })
  const cast = [...councilPoints(), ...everyone]
  const hero = fit(cast, OVERVIEW_DIRECTION, 8)
  // A phone is too narrow for the row of desks side by side, so look along the row instead
  return viewDistance(hero) > MAX_CAMERA_DISTANCE ? fit(cast, NARROW_OVERVIEW_DIRECTION, 8) : hero
}

function formatBangkokClock(): string {
  try {
    return new Intl.DateTimeFormat('th-TH', {
      timeZone: 'Asia/Bangkok',
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    }).format(new Date())
  } catch {
    const now = new Date()
    return `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}`
  }
}

export default function RoundtableRobloxStage3D({
  personas,
  turns,
  prioritizedSpeakers,
  activeTurnId,
  activeSpeakerId,
  thinkingSpeakerId,
  isStreaming = false,
  thinkingStage,
  mutedSpeakers,
  primaryTicker,
  finalRating,
  hasRecentSandboxMath = false,
  voiceEnabled = true,
  getVoiceEnergy,
  showContextGuide = false,
  isExpanded = false,
  fullViewport = false,
  onToggleExpanded,
  onToggleVoiceEnabled,
  onToggleContextGuide,
  onToggleMute,
  onMentionSpeaker,
  onInspectSpeaker,
  onCustomizeSpeaker,
  onSwitchTo2D,
}: RoundtableRobloxStage3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const overlayRefs = useRef<Record<string, HTMLDivElement | null>>({})

  // HUD interactive controls — the room opens in morning light
  const [showNameplates, setShowNameplates] = useState(true)
  const [showBubbles, setShowBubbles] = useState(true)
  const [lightingMode, setLightingMode] = useState<LightingThemeMode>('day')
  const [cameraMode, setCameraMode] = useState<CameraPresetMode>('overview')
  const [demoStepIndex, setDemoStepIndex] = useState<number | null>(null)
  const [demoAutoPlay, setDemoAutoPlay] = useState(false)
  const [clockLabel, setClockLabel] = useState(() => formatBangkokClock())
  const [focusSpeakerId, setFocusSpeakerId] = useState<string | null>(null)
  const [highQuality, setHighQuality] = useState(readHighQualityPreference)
  const [hoverPick, setHoverPick] = useState<StagePick | null>(null)
  const [priceCurrency, setPriceCurrency] = useState<string | null>(null)
  const tooltipRef = useRef<HTMLDivElement | null>(null)
  const [webglReady] = useState(() => canUseWebGL())
  const [ohlcvCandles, setOhlcvCandles] = useState<OHLCVCandleDTO[] | undefined>(undefined)

  // Fetch live OHLCV bars for the central 3D candlestick hologram when WebGL & ticker are active
  useEffect(() => {
    const ticker = primaryTicker?.trim()
    // Never leave the previous ticker's prices on screen under a new name
    setOhlcvCandles(undefined)
    if (!webglReady || !ticker) return
    const controller = new AbortController()
    api
      .getEquityOHLCV(ticker, '1mo', '1d', controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) {
          setOhlcvCandles(res.candles)
          setPriceCurrency(res.currency)
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setOhlcvCandles(undefined)
        }
      })
    return () => controller.abort()
  }, [webglReady, primaryTicker])

  // Update Bangkok clock every 30s
  useEffect(() => {
    const id = window.setInterval(() => setClockLabel(formatBangkokClock()), 30_000)
    return () => window.clearInterval(id)
  }, [])

  // Auto-advance walkthrough demo steps cleanly when user clicks "สาธิต"
  useEffect(() => {
    if (!demoAutoPlay || demoStepIndex === null) return
    const timer = window.setInterval(() => {
      setDemoStepIndex((prev) => {
        if (prev === null) return 0
        return (prev + 1) % ROUNDTABLE_STEPPER_STEPS.length
      })
    }, 3400)
    return () => window.clearInterval(timer)
  }, [demoAutoPlay, demoStepIndex])

  // Build resolved persona metadata map for all 7 stage characters
  const metasById = useMemo(() => {
    const map: Record<string, SpeakerVisualMeta> = {}
    for (const sid of ALL_STAGE_CHARACTER_IDS) {
      map[sid] = getSpeakerMeta(sid, personas)
    }
    return map
  }, [personas])

  const orderedPanelIds = useMemo(
    () => getOrderedSeatIds(personas, false).filter((sid) => sid !== 'hermes_moderator'),
    [personas],
  )

  const latestStancesBySpeaker = useMemo(() => {
    const map: Record<string, RoundtableStanceType> = {}
    for (const t of turns) {
      if (t.stance_tag) map[t.speaker_id] = t.stance_tag
    }
    return map
  }, [turns])

  // Compute deterministic Choreography targets for all 7 avatars
  const choreography = useMemo(
    () =>
      computeRoundtableChoreography({
        metasById,
        orderedPanelIds,
        turns,
        activeTurnId,
        activeSpeakerId,
        thinkingSpeakerId,
        isStreaming,
        roundStage: thinkingStage ?? null,
        hasActiveSandboxMath: hasRecentSandboxMath,
        finalRating,
        demoStepIndex,
      }),
    [
      metasById,
      orderedPanelIds,
      turns,
      activeTurnId,
      activeSpeakerId,
      thinkingSpeakerId,
      isStreaming,
      thinkingStage,
      hasRecentSandboxMath,
      finalRating,
      demoStepIndex,
    ],
  )

  // Keep latest choreography & mode refs readable inside RAF loop without tearing down WebGL scene
  const choreographyRef = useRef(choreography)
  choreographyRef.current = choreography
  const cameraModeRef = useRef(cameraMode)
  cameraModeRef.current = cameraMode
  const lightingModeRef = useRef(lightingMode)
  lightingModeRef.current = lightingMode
  const hasRecentSandboxMathRef = useRef(hasRecentSandboxMath)
  hasRecentSandboxMathRef.current = hasRecentSandboxMath
  const getVoiceEnergyRef = useRef(getVoiceEnergy)
  getVoiceEnergyRef.current = getVoiceEnergy
  const focusSpeakerIdRef = useRef(focusSpeakerId)
  focusSpeakerIdRef.current = focusSpeakerId
  const callbacksRef = useRef({
    onMentionSpeaker,
    onInspectSpeaker,
  })
  callbacksRef.current = { onMentionSpeaker, onInspectSpeaker }

  /** Clicking a guru (in the scene or on the nameplate) moves the camera in and tags them */
  const selectGuru = (sid: string) => {
    if (sceneHandlesRef.current) sceneHandlesRef.current.userDraggedCamera = false
    setFocusSpeakerId(sid)
    if (sid !== 'user' && choreographyRef.current.targetsById[sid]?.isEnabled) {
      callbacksRef.current.onMentionSpeaker?.(sid)
    }
  }
  const selectGuruRef = useRef(selectGuru)
  selectGuruRef.current = selectGuru

  useEffect(() => {
    if (!focusSpeakerId) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setFocusSpeakerId(null)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [focusSpeakerId])

  const wallboardPayload = useMemo(() => {
    const activeStep =
      choreography.activeStepIndex >= 0
        ? ROUNDTABLE_STEPPER_STEPS[choreography.activeStepIndex]
        : null
    const demoStances: Record<string, RoundtableStanceType> = { ...latestStancesBySpeaker }
    if (choreography.isDemoActive) {
      for (const [sid, t] of Object.entries(choreography.targetsById)) {
        if (t.stanceTag) demoStances[sid] = t.stanceTag
      }
    }
    return {
      primaryTicker,
      finalRating:
        choreography.isDemoActive && choreography.effectiveStage === 'synthesis'
          ? 'OVERWEIGHT'
          : finalRating,
      activeStageLabel: activeStep?.fullLabel ?? 'รอเปิดวาระประชุมสภากูรู',
      stancesBySpeaker: demoStances,
      candles: ohlcvCandles,
    }
  }, [
    primaryTicker,
    finalRating,
    choreography,
    latestStancesBySpeaker,
    ohlcvCandles,
  ])
  const wallboardPayloadRef = useRef(wallboardPayload)
  wallboardPayloadRef.current = wallboardPayload

  // Store Three.js handles cleanly across lighting / wallboard updates
  const sceneHandlesRef = useRef<{
    room: RobloxRoomHandle
    scene: THREE.Scene
    camera: THREE.PerspectiveCamera
    renderer: THREE.WebGLRenderer
    controls: OrbitControls
    avatars: Record<string, RobloxR6AvatarHandle>
    envRenderTarget: THREE.WebGLRenderTarget | null
    userDraggedCamera: boolean
    maxPixelRatio: number
    postFx: StagePostFx | null
    resize: () => void
  } | null>(null)

  // Sync lighting mode immediately on state changes
  useEffect(() => {
    const handles = sceneHandlesRef.current
    if (!handles) return
    handles.room.applyLightingTheme(lightingMode)
    handles.envRenderTarget?.dispose()
    handles.envRenderTarget = applyStageAtmosphere(handles.scene, handles.renderer, lightingMode)
  }, [lightingMode])

  useEffect(() => {
    const handles = sceneHandlesRef.current
    if (!handles) return
    handles.room.updateWallboards(wallboardPayload)
  }, [wallboardPayload])

  // Choosing a camera mode or a guru hands the camera back to automatic framing
  useEffect(() => {
    if (sceneHandlesRef.current) sceneHandlesRef.current.userDraggedCamera = false
  }, [cameraMode, focusSpeakerId])

  // Main Three.js Scene Initialization & Lifecycle
  useEffect(() => {
    const container = containerRef.current
    if (!container || !webglReady) return

    const reducedMotion = prefersReducedMotion()

    const scene = new THREE.Scene()

    const width = Math.max(container.clientWidth, 320)
    const height = Math.max(container.clientHeight, 240)
    const camera = new THREE.PerspectiveCamera(CAMERA_FOV, width / height, 0.2, 420)

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    })
    renderer.shadowMap.enabled = true
    renderer.shadowMap.type = THREE.PCFShadowMap
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.domElement.style.display = 'block'
    renderer.domElement.style.width = '100%'
    renderer.domElement.style.height = '100%'
    renderer.domElement.setAttribute('aria-hidden', 'true')
    container.appendChild(renderer.domElement)

    const envRenderTarget = applyStageAtmosphere(scene, renderer, lightingModeRef.current)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controls.minDistance = 2.6
    controls.maxDistance = MAX_CAMERA_DISTANCE
    controls.minPolarAngle = 0.28
    controls.maxPolarAngle = Math.PI / 2.22 // Prevent orbiting underground

    const room = buildRobloxTycoonRoom(renderer.capabilities.getMaxAnisotropy())
    room.applyLightingTheme(lightingModeRef.current)
    scene.add(room.group)

    // Spawn all 7 Roblox R6 character avatars cleanly at their initial choreography targets
    const avatars: Record<string, RobloxR6AvatarHandle> = {}
    const livePos: Record<string, THREE.Vector3> = {}
    const liveRotY: Record<string, number> = {}
    const initialTargets = choreographyRef.current.targetsById

    for (const sid of ALL_STAGE_CHARACTER_IDS) {
      const avatar = createRobloxR6Avatar(metasById[sid]!)
      const initT = initialTargets[sid]
      if (initT) {
        avatar.root.position.set(initT.targetPos.x, initT.targetPos.y, initT.targetPos.z)
        avatar.root.rotation.y = initT.targetRotY
      }
      scene.add(avatar.root)
      avatars[sid] = avatar
      livePos[sid] = avatar.root.position.clone()
      liveRotY[sid] = avatar.root.rotation.y
    }

    const handlesObj: NonNullable<typeof sceneHandlesRef.current> = {
      room,
      scene,
      camera,
      renderer,
      controls,
      avatars,
      envRenderTarget,
      userDraggedCamera: false,
      maxPixelRatio: 1.5,
      postFx: null,
      resize: () => handleResize(),
    }
    sceneHandlesRef.current = handlesObj

    // Initial Wallboard draw right after mount
    room.updateWallboards(wallboardPayloadRef.current)

    // Pointer picking runs only against invisible hit volumes, at most once per frame
    const pickTargets = [...room.pickTargets, ...Object.values(avatars).map((a) => a.hitMesh)]
    const raycaster = new THREE.Raycaster()
    const ndc = new THREE.Vector2()
    const pointer = { x: 0, y: 0, inside: false, changed: false }
    const pointerDown = { x: 0, y: 0, active: false }
    let hovered: StagePick | null = null

    const pickAt = (clientX: number, clientY: number): StagePick | null => {
      const rect = renderer.domElement.getBoundingClientRect()
      if (!rect.width || !rect.height) return null
      ndc.set(
        ((clientX - rect.left) / rect.width) * 2 - 1,
        -((clientY - rect.top) / rect.height) * 2 + 1,
      )
      raycaster.setFromCamera(ndc, camera)
      return resolvePick(raycaster.intersectObjects(pickTargets, false))
    }
    const applyHover = (next: StagePick | null) => {
      if (pickKey(next) === pickKey(hovered)) return
      hovered = next
      room.hologram.setHoveredCandle(next?.kind === 'candle' ? next.index : null)
      renderer.domElement.style.cursor = next ? 'pointer' : 'grab'
      setHoverPick(next)
    }

    const onPointerMove = (e: PointerEvent) => {
      pointer.x = e.clientX
      pointer.y = e.clientY
      pointer.inside = e.pointerType !== 'touch'
      pointer.changed = true
      if (
        pointerDown.active &&
        Math.hypot(e.clientX - pointerDown.x, e.clientY - pointerDown.y) > 6
      ) {
        handlesObj.userDraggedCamera = true
      }
    }
    const onPointerLeave = () => {
      pointer.inside = false
      pointer.changed = true
    }
    const onPointerDown = (e: PointerEvent) => {
      pointerDown.x = e.clientX
      pointerDown.y = e.clientY
      pointerDown.active = true
    }
    const onPointerCancel = () => {
      pointerDown.active = false
    }
    const onWheel = () => {
      handlesObj.userDraggedCamera = true
    }
    const onPointerUp = (e: PointerEvent) => {
      const wasDown = pointerDown.active
      pointerDown.active = false
      if (!wasDown || Math.hypot(e.clientX - pointerDown.x, e.clientY - pointerDown.y) > 6) return
      const pick = pickAt(e.clientX, e.clientY)
      if (!pick) return
      if (pick.kind === 'avatar') {
        selectGuruRef.current(pick.speakerId)
      } else if (pick.kind === 'desk') {
        callbacksRef.current.onInspectSpeaker?.(pick.speakerId)
      } else {
        setFocusSpeakerId(null)
        setCameraMode((prev) => (prev === 'council' ? 'overview' : 'council'))
      }
    }
    const canvasEl = renderer.domElement
    canvasEl.style.cursor = 'grab'
    canvasEl.addEventListener('pointermove', onPointerMove)
    canvasEl.addEventListener('pointerleave', onPointerLeave)
    canvasEl.addEventListener('pointerdown', onPointerDown)
    canvasEl.addEventListener('pointerup', onPointerUp)
    canvasEl.addEventListener('pointercancel', onPointerCancel)
    canvasEl.addEventListener('wheel', onWheel, { passive: true })

    // One glowing floor ring marks whatever the pointer is on
    const hoverRing = new THREE.Mesh(
      new THREE.RingGeometry(0.86, 1, 56),
      new THREE.MeshBasicMaterial({
        color: '#FDE68A',
        transparent: true,
        opacity: 0,
        depthWrite: false,
        side: THREE.DoubleSide,
        toneMapped: false,
      }),
    )
    hoverRing.rotation.x = -Math.PI / 2
    hoverRing.position.y = 0.06
    hoverRing.visible = false
    scene.add(hoverRing)

    // Handle ResizeObserver dynamically when toggling Compact <-> Theatre or sidebar
    const handleResize = () => {
      if (!container) return
      const w = Math.max(container.clientWidth, 320)
      const h = Math.max(container.clientHeight, 240)
      const ratio = Math.min(window.devicePixelRatio || 1, handlesObj.maxPixelRatio)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setPixelRatio(ratio)
      renderer.setSize(w, h)
      handlesObj.postFx?.setSize(w, h, ratio)
    }
    handleResize()
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(handleResize) : null
    ro?.observe(container)

    const timer = new THREE.Timer()
    const anchorWorldPos = new THREE.Vector3()
    const goalPos = new THREE.Vector3()
    const goalTarget = new THREE.Vector3()
    const viewShift = new THREE.Vector2()
    const labelSizes: Record<string, { width: number; height: number }> = {}
    let insets = NO_INSETS
    // Labels keep clear of the panels exactly as they are, even where the scene has to run under them
    let labelInsets = NO_INSETS
    let framedKey = ''
    let framedChoreo: ChoreographyOutput | null = null
    let cameraMoving = false
    let firstFrame = true
    let frame = 0
    let rafId = 0

    /** Re-frames only when the mode, focus, cast positions or free space actually change */
    const updateCamera = (choreo: ChoreographyOutput, w: number, h: number, dt: number) => {
      const mode = cameraModeRef.current
      const focusId = focusSpeakerIdRef.current
      const snap = reducedMotion || firstFrame
      const key = [mode, focusId, w, h, ...Object.values(insets).map(Math.round)].join('|')
      if (key !== framedKey || choreo !== framedChoreo) {
        framedKey = key
        framedChoreo = choreo
        const view = computeStageView(mode, focusId, choreo, w, h, insets)
        if (handlesObj.userDraggedCamera && mode === 'follow') {
          // Keep the angle and distance the user chose; only slide along with the speaker
          goalPos.copy(camera.position).sub(controls.target).add(view.target as THREE.Vector3)
        } else {
          goalPos.copy(view.pos as THREE.Vector3)
        }
        goalTarget.copy(view.target as THREE.Vector3)
        cameraMoving = !handlesObj.userDraggedCamera || mode === 'follow'
      }
      if (pointerDown.active && handlesObj.userDraggedCamera) cameraMoving = false
      if (cameraMoving) {
        const alpha = snap ? 1 : 1 - Math.exp(-dt * 4.2)
        camera.position.lerp(goalPos, alpha)
        controls.target.lerp(goalTarget, alpha)
        if (camera.position.distanceTo(goalPos) < 0.01) cameraMoving = false
      }

      // Slide the picture so the scene centre sits in the middle of the uncovered area
      const shiftX = (insets.right - insets.left) / 2
      const shiftY = (insets.bottom - insets.top) / 2
      const shiftAlpha = snap ? 1 : 1 - Math.exp(-dt * 6)
      viewShift.x += (shiftX - viewShift.x) * shiftAlpha
      viewShift.y += (shiftY - viewShift.y) * shiftAlpha
      camera.setViewOffset(w, h, viewShift.x, viewShift.y, w, h)
      firstFrame = false
    }

    const updateHover = (elapsed: number, dt: number) => {
      // Re-check while the camera glides too, because things move under a resting pointer
      if (pointer.changed || (pointer.inside && frame % 6 === 0)) {
        pointer.changed = false
        const dragging = pointerDown.active && handlesObj.userDraggedCamera
        applyHover(pointer.inside && !dragging ? pickAt(pointer.x, pointer.y) : null)
      }
      const mat = hoverRing.material
      let radius = 0
      if (hovered?.kind === 'avatar') {
        const at = livePos[hovered.speakerId]
        if (at) hoverRing.position.set(at.x, 0.06, at.z)
        radius = 0.72
      } else if (hovered?.kind === 'desk') {
        const at = WORKSTATION_SLOTS[hovered.speakerId]?.deskPos
        if (at) hoverRing.position.set(at.x, 0.06, at.z)
        radius = 1.5
      } else if (hovered) {
        const { x, z } = ROOM_LAYOUT.councilCenter
        hoverRing.position.set(x, 0.06, z)
        radius = 2.2
      }
      mat.opacity = THREE.MathUtils.lerp(
        mat.opacity,
        hovered ? 0.95 : 0,
        reducedMotion ? 1 : Math.min(1, dt * 14),
      )
      hoverRing.visible = mat.opacity > 0.02
      if (radius) {
        hoverRing.scale.setScalar(radius * (reducedMotion ? 1 : 1 + Math.sin(elapsed * 4) * 0.025))
      }

      const tip = tooltipRef.current
      if (tip && hovered) {
        const rect = container.getBoundingClientRect()
        const x = Math.min(pointer.x - rect.left + 16, rect.width - tip.offsetWidth - 8)
        const y = Math.min(pointer.y - rect.top + 18, rect.height - tip.offsetHeight - 8)
        tip.style.transform = `translate3d(${x.toFixed(0)}px, ${y.toFixed(0)}px, 0)`
      }
    }

    const tick = (now: number) => {
      rafId = window.requestAnimationFrame(tick)
      timer.update(now)
      frame += 1
      const dt = Math.min(0.05, timer.getDelta())
      const elapsed = timer.getElapsed()
      const curChoreo = choreographyRef.current

      const curW = container.clientWidth
      const curH = container.clientHeight
      // Panels open and close outside this component, so their size is sampled a few times a second
      if (curW > 0 && curH > 0) {
        if (frame % 15 === 1) {
          labelInsets = measureStageInsets(container)
          insets = normalizeInsets(labelInsets, curW, curH)
        }
        updateCamera(curChoreo, curW, curH, dt)
        const swing = orbitAzimuthLimits(
          controls.target,
          Math.hypot(camera.position.x - controls.target.x, camera.position.z - controls.target.z),
          WALL_X,
          WALL_Z,
        )
        controls.minAzimuthAngle = swing.min
        controls.maxAzimuthAngle = swing.max
        controls.update()
        camera.updateMatrixWorld()
      }

      // Sample live voice audio amplitude once per frame (with gentle demo fallback during walkthrough)
      const meteredEnergy = getVoiceEnergyRef.current?.() ?? 0
      const demoFallbackEnergy =
        meteredEnergy <= 0.02 && curChoreo.isDemoActive && curChoreo.spotlightSpeakerId
          ? 0.32 + 0.44 * Math.abs(Math.sin(elapsed * 8.4))
          : 0
      const activeVoiceEnergy = Math.max(meteredEnergy, demoFallbackEnergy)

      const bubbles: StageBubble[] = []

      // 1. Move & Animate each Roblox R6 character toward choreography targets
      for (const sid of ALL_STAGE_CHARACTER_IDS) {
        const avatar = avatars[sid]
        const target = curChoreo.targetsById[sid]
        const pos = livePos[sid]
        if (!avatar || !target || !pos) continue

        const dx = target.targetPos.x - pos.x
        const dz = target.targetPos.z - pos.z
        const distXZ = Math.hypot(dx, dz)

        let activePose = target.pose
        if (reducedMotion) {
          pos.set(target.targetPos.x, target.targetPos.y, target.targetPos.z)
          liveRotY[sid] = target.targetRotY
        } else if (distXZ > 0.08) {
          // Obstacle-aware R6 Walk Cycle interpolation toward destination (avoids Holotable & walks through CEO doorway)
          const nextPos = computeObstacleAwareStep(
            { x: pos.x, y: pos.y, z: pos.z },
            target.targetPos,
            dt * 4.4,
          )
          const stepDx = nextPos.x - pos.x
          const stepDz = nextPos.z - pos.z
          pos.set(nextPos.x, nextPos.y, nextPos.z)
          const walkYaw =
            Math.hypot(stepDx, stepDz) > 1e-4 ? Math.atan2(stepDx, stepDz) : Math.atan2(dx, dz)
          liveRotY[sid] =
            (liveRotY[sid] ?? 0) +
            wrapAngleDelta(liveRotY[sid] ?? 0, walkYaw) * Math.min(1, dt * 10)
          activePose = 'walk'
        } else {
          pos.set(target.targetPos.x, target.targetPos.y, target.targetPos.z)
          liveRotY[sid] =
            (liveRotY[sid] ?? 0) +
            wrapAngleDelta(liveRotY[sid] ?? 0, target.targetRotY) * Math.min(1, dt * 8)
        }

        avatar.root.position.copy(pos)
        avatar.root.rotation.y = liveRotY[sid] ?? 0

        const avatarSpeaking = target.isSpeaking && activePose !== 'walk'
        animateRobloxR6Avatar(
          avatar,
          activePose,
          elapsed,
          avatarSpeaking,
          target.isThinking && activePose !== 'walk',
          reducedMotion,
          target.headLookYaw ?? 0,
          dt,
          avatarSpeaking ? activeVoiceEnergy : 0,
        )

        // Direct DOM 3D-to-2D Screen Projection with camera depth zIndex & safe viewport margins
        const overlayEl = overlayRefs.current[sid]
        if (overlayEl && curW > 0 && curH > 0) {
          avatar.headAnchor.getWorldPosition(anchorWorldPos)
          anchorWorldPos.project(camera)
          if (anchorWorldPos.z >= -1 && anchorWorldPos.z <= 1) {
            const rawX = (anchorWorldPos.x * 0.5 + 0.5) * curW
            const rawY = (-anchorWorldPos.y * 0.5 + 0.5) * curH
            if (frame % 6 === 1 || !labelSizes[sid]) {
              labelSizes[sid] = { width: overlayEl.offsetWidth, height: overlayEl.offsetHeight }
            }
            const label = clampLabelPosition(
              { x: rawX, y: rawY },
              labelSizes[sid],
              { width: curW, height: curH },
              labelInsets,
            )
            // A name far from its owner is misleading, so only the active speaker's label may travel
            const strayed =
              Math.hypot(label.x - rawX, label.y - rawY) > 90 ||
              Math.abs(label.x - rawX) > 45 ||
              rawY > curH - labelInsets.bottom
            const visible = !strayed || target.isSpeaking || target.isThinking
            const depthOrder = target.showBubble
              ? 200
              : Math.max(1, Math.min(100, Math.round((1 - (anchorWorldPos.z * 0.5 + 0.5)) * 100)))
            if (target.showBubble && visible) bubbles.push({ el: overlayEl, label, size: labelSizes[sid] })
            overlayEl.style.opacity = visible ? '1' : '0'
            overlayEl.style.visibility = visible ? 'visible' : 'hidden'
            overlayEl.style.zIndex = String(depthOrder)
            placeLabel(overlayEl, label)
          } else {
            overlayEl.style.opacity = '0'
            overlayEl.style.visibility = 'hidden'
          }
        }
      }
      if (bubbles.length === 2) {
        const [a, b] = bubbles as [StageBubble, StageBubble]
        const stageSize = { width: curW, height: curH }
        const moved = arrangeLabelPair(a.label, a.size, b.label, b.size, stageSize, labelInsets)
        placeLabel(a.el, moved[0])
        placeLabel(b.el, moved[1])
      }

      // 2. Pointer feedback and the spotlight on whoever has the floor
      updateHover(elapsed, dt)
      room.updateSpeakerSpot(
        curChoreo.spotlightSpeakerId ? (livePos[curChoreo.spotlightSpeakerId] ?? null) : null,
        dt,
        reducedMotion,
      )

      // 3. Moving parts of the room: price chart, debate ring, calculator and clouds
      room.animateRoomEffects(
        elapsed,
        curChoreo.effectiveStage === 'crossfire',
        hasRecentSandboxMathRef.current ||
          (curChoreo.isDemoActive && curChoreo.effectiveStage === 'user_interjection'),
        reducedMotion,
        curChoreo.spotlightSpeakerId ? activeVoiceEnergy : 0,
      )

      if (handlesObj.postFx) handlesObj.postFx.render()
      else renderer.render(scene, camera)
    }

    rafId = window.requestAnimationFrame(tick)

    return () => {
      window.cancelAnimationFrame(rafId)
      ro?.disconnect()
      canvasEl.removeEventListener('pointermove', onPointerMove)
      canvasEl.removeEventListener('pointerleave', onPointerLeave)
      canvasEl.removeEventListener('pointerdown', onPointerDown)
      canvasEl.removeEventListener('pointerup', onPointerUp)
      canvasEl.removeEventListener('pointercancel', onPointerCancel)
      canvasEl.removeEventListener('wheel', onWheel)
      setHoverPick(null)
      controls.dispose()
      timer.dispose()
      hoverRing.geometry.dispose()
      hoverRing.material.dispose()
      handlesObj.postFx?.dispose()
      handlesObj.postFx = null
      handlesObj.envRenderTarget?.dispose()
      for (const sid of ALL_STAGE_CHARACTER_IDS) {
        const av = avatars[sid]
        if (av) disposeRobloxR6Avatar(av)
      }
      room.dispose()
      renderer.dispose()
      // Hands the GPU memory back now; browsers also cap how many live contexts a page may hold
      renderer.forceContextLoss()
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement)
      }
      sceneHandlesRef.current = null
    }
    // Re-build Three scene only if WebGL availability changes or persona catalog identities reset
  }, [webglReady, metasById])

  // High-quality mode: glow is downloaded and created only when switched on
  useEffect(() => {
    try {
      window.localStorage.setItem(HIGH_QUALITY_STORAGE_KEY, highQuality ? '1' : '0')
    } catch {
      // Ignore storage failures in restricted contexts
    }
    const handles = sceneHandlesRef.current
    if (!handles) return
    let cancelled = false
    handles.maxPixelRatio = highQuality ? 2 : 1.5
    handles.resize()
    if (highQuality) {
      void import('./stagePostFx')
        .then(({ createStagePostFx }) => {
          if (cancelled) return
          // Sunlight on the glossy floor is already bright, so daytime needs only a hint of glow
          handles.postFx = createStagePostFx(
            handles.renderer,
            handles.scene,
            handles.camera,
            () => STAGE_LIGHTING[lightingModeRef.current].glow,
          )
        })
        .catch(() => {
          // The plain renderer keeps working when the optional effect cannot load
        })
    }
    return () => {
      cancelled = true
      handles.postFx?.dispose()
      handles.postFx = null
    }
  }, [highQuality, webglReady, metasById])

  const cycleCameraMode = () => {
    setFocusSpeakerId(null)
    setCameraMode((prev) =>
      prev === 'overview' ? 'council' : prev === 'council' ? 'follow' : 'overview',
    )
  }

  const toggleDemoMode = () => {
    if (choreography.isDemoActive) {
      setDemoAutoPlay(false)
      setDemoStepIndex(null)
    } else {
      setDemoStepIndex(0)
      setDemoAutoPlay(true)
    }
  }

  const hoverInfo = ((): { title: string; lines: string[] } | null => {
    if (!hoverPick) return null
    if (hoverPick.kind === 'candle') {
      const bar = sceneHandlesRef.current?.room.hologram.getCandleBar(hoverPick.index)
      return bar ? describeBar(bar, primaryTicker, priceCurrency) : null
    }
    if (hoverPick.kind === 'holo') {
      return {
        title: 'โต๊ะสภากูรู',
        lines: [cameraMode === 'council' ? 'คลิกเพื่อดูทั้งห้อง' : 'คลิกเพื่อซูมเข้าโต๊ะ'],
      }
    }
    const meta = metasById[hoverPick.speakerId]
    if (!meta) return null
    if (hoverPick.kind === 'desk') {
      return { title: `โต๊ะทำงานของ ${meta.shortName}`, lines: ['คลิกเพื่อดูกรอบคิด'] }
    }
    const canMention =
      hoverPick.speakerId !== 'user' && choreography.targetsById[hoverPick.speakerId]?.isEnabled
    return {
      title: `${meta.emoji} ${meta.shortName}`,
      lines: [
        meta.roleLensLabel,
        canMention ? 'คลิกเพื่อซูมดูและแท็กถาม' : 'คลิกเพื่อซูมดู',
      ].filter(Boolean),
    }
  })()

  const cameraModeLabel =
    cameraMode === 'overview' ? 'ทั้งห้อง' : cameraMode === 'council' ? 'โต๊ะสภา' : 'ตามคนพูด'

  const stageHeightClass = fullViewport
    ? 'h-full w-full'
    : isExpanded
      ? 'h-[430px] sm:h-[480px]'
      : 'h-[268px] sm:h-[296px]'

  return (
    <div
      data-testid="roundtable-roblox-stage-3d"
      data-full-viewport={fullViewport ? 'true' : 'false'}
      className={`relative w-full select-none overflow-hidden transition-all duration-300 ${
        fullViewport ? '' : 'rounded-2xl border shadow-inner'
      } ${stageHeightClass} ${
        lightingMode === 'day'
          ? 'border-sky-300/80 bg-gradient-to-b from-[#E2EEF8] to-[#F1F7FC]'
          : 'border-slate-700/80 bg-[#122638]'
      }`}
    >
      {/* WebGL Canvas Host */}
      <div ref={containerRef} className="absolute inset-0" />

      {/* Fallback Scenic Isometric Stage when running in headless jsdom / non-WebGL browsers */}
      {!webglReady && (
        <div
          data-testid="roundtable-webgl-fallback"
          className="absolute inset-0 flex flex-col items-center justify-center gap-2 px-4 text-center"
        >
          <p
            className={`text-xs font-semibold ${
              lightingMode === 'day' ? 'text-slate-700' : 'text-sky-200'
            }`}
          >
            🎮 โหมดเวที Roblox 3D พร้อมทำงานในเบราว์เซอร์จริง (ปิด WebGL ชั่วคราวในสภาพแวดล้อมทดสอบนี้)
          </p>
          <div className="flex flex-wrap items-center justify-center gap-2">
            {ALL_STAGE_CHARACTER_IDS.map((sid) => {
              const meta = metasById[sid]!
              const target = choreography.targetsById[sid]
              if (!target) return null
              return (
                <button
                  key={sid}
                  type="button"
                  disabled={sid === 'user' || !target.isEnabled}
                  onClick={() => {
                    if (sid !== 'user' && target.isEnabled) onMentionSpeaker?.(sid)
                  }}
                  className={`inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1 text-[11px] font-semibold transition-colors ${
                    target.isSpeaking
                      ? 'border-sky-400 bg-sky-500/25 text-white ring-1 ring-sky-300'
                      : 'border-slate-600/70 bg-slate-800/80 text-slate-100 hover:border-sky-400/70'
                  }`}
                >
                  <span>{meta.emoji}</span>
                  <span>{meta.shortName}</span>
                  {target.stanceTag && (
                    <span className="rounded bg-white/15 px-1 text-[11px] font-bold">
                      {target.stanceTag}
                    </span>
                  )}
                </button>
              )
            })}
          </div>
        </div>
      )}

      {/* 3D-to-2D Projected Roblox BillboardGui Nameplates & Chat Bubbles */}
      {webglReady && (
        <div className="pointer-events-none select-none absolute inset-0 isolate overflow-hidden">
          {ALL_STAGE_CHARACTER_IDS.map((sid) => {
            const meta = metasById[sid]!
            const target = choreography.targetsById[sid]
            if (!target) return null
            const isMuted = mutedSpeakers.has(sid)
            const isPrioritized = prioritizedSpeakers.includes(sid)
            const visibleNameplate = showNameplates || target.isSpeaking || target.isThinking

            return (
              <div
                key={sid}
                ref={(el) => {
                  overlayRefs.current[sid] = el
                }}
                style={{ opacity: 0, left: 0, top: 0 }}
                className="absolute will-change-transform"
              >
                <div className="flex flex-col items-center gap-1">
                  {/* Speech Bubble (Clean white Roblox Chat Bubble matching Metropolitan style) */}
                  {showBubbles && target.showBubble && target.bubbleText && (
                    <div className="relative max-w-[218px] rounded-2xl border border-white bg-white/95 px-3 py-1.5 text-[11px] leading-snug text-[#18374c] shadow-xl ring-1 ring-cyan-500/30">
                      <div className="mb-0.5 flex items-center justify-between gap-1.5">
                        <span
                          className="font-extrabold"
                          style={{ color: meta.accentColor }}
                        >
                          {meta.emoji} {meta.shortName}
                        </span>
                        {target.stanceTag && (
                          <span
                            className={`rounded border px-1 py-0 text-[11px] font-bold ${stanceBadgeClass(
                              target.stanceTag,
                            )}`}
                          >
                            {target.stanceTag}
                          </span>
                        )}
                      </div>
                      <p className="line-clamp-2 font-medium text-slate-800">
                        {target.bubbleText}
                      </p>
                      <span
                        aria-hidden="true"
                        className="absolute -bottom-1.5 left-1/2 h-2.5 w-2.5 -translate-x-1/2 rotate-45 border-b border-r border-white bg-white/95"
                      />
                    </div>
                  )}

                  {/* Roblox Nameplate Pill */}
                  {visibleNameplate && (
                    <div className="pointer-events-auto group/pin flex items-center gap-1 rounded-full border border-white/20 bg-slate-900/85 px-2 py-0.5 text-[11px] font-semibold text-white shadow-md backdrop-blur-sm">
                      <button
                        type="button"
                        disabled={sid === 'user' || !target.isEnabled}
                        onClick={() => {
                          if (sid !== 'user' && target.isEnabled) selectGuru(sid)
                        }}
                        title={
                          sid === 'user'
                            ? 'อวาตาร์เจ้าของพอร์ต'
                            : `คลิกเพื่อซูมดูและแท็ก @${meta.shortName}`
                        }
                        className="flex items-center gap-1 rounded-full text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400 disabled:cursor-default"
                      >
                        <span
                          aria-hidden="true"
                          className={`h-2 w-2 shrink-0 rounded-full ${
                            target.isSpeaking ? 'animate-pulse' : ''
                          }`}
                          style={{ backgroundColor: meta.accentColor }}
                        />
                        <span>{meta.shortName}</span>
                        {isPrioritized && sid !== 'user' && (
                          <span className="text-amber-400" title="Role Model">
                            ★
                          </span>
                        )}
                        {!target.isEnabled && (
                          <span className="text-[11px] text-slate-300">💤</span>
                        )}
                      </button>

                      {sid !== 'user' && (
                        <span className="hidden items-center gap-0.5 border-l border-white/15 pl-1 group-hover/pin:inline-flex">
                          {onCustomizeSpeaker && (
                            <button
                              type="button"
                              aria-label={`ตั้งค่าเสียง ${meta.shortName}`}
                              onClick={() => onCustomizeSpeaker(sid)}
                              className="rounded p-0.5 text-slate-300 hover:bg-white/15 hover:text-white"
                            >
                              <SlidersIcon className="h-2.5 w-2.5" />
                            </button>
                          )}
                          <button
                            type="button"
                            aria-label={
                              isMuted ? `เปิดเสียง ${meta.shortName}` : `ปิดเสียง ${meta.shortName}`
                            }
                            onClick={() => onToggleMute(sid)}
                            className={`rounded p-0.5 ${
                              isMuted
                                ? 'text-rose-400 hover:bg-rose-500/20'
                                : 'text-slate-300 hover:bg-white/15 hover:text-white'
                            }`}
                          >
                            {isMuted ? (
                              <VolumeOffIcon className="h-2.5 w-2.5" />
                            ) : (
                              <VolumeOnIcon className="h-2.5 w-2.5" />
                            )}
                          </button>
                        </span>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      )}

      {/* Pointer tooltip: names what is under the cursor and what a click does */}
      {webglReady && (
        <div
          ref={tooltipRef}
          data-testid="roundtable-stage-tooltip"
          className={`pointer-events-none absolute left-0 top-0 z-10 max-w-[240px] rounded-xl border border-amber-200/40 bg-slate-900/95 px-2.5 py-1.5 text-[11px] text-slate-200 shadow-xl ${
            hoverInfo ? '' : 'invisible'
          }`}
        >
          <p className="font-bold text-amber-100">{hoverInfo?.title}</p>
          {hoverInfo?.lines.map((line) => (
            <p key={line} className="whitespace-pre tabular-nums">
              {line}
            </p>
          ))}
        </div>
      )}

      {/* TOP HUD BAR: Compact 6-Step Stepper + Clock + Demo / 2D Toggle */}
      <div
        data-stage-inset="top"
        className={`pointer-events-none absolute inset-x-0 top-0 flex flex-col gap-1.5 ${
          fullViewport ? 'px-3 pb-2 pt-[58px]' : 'p-2'
        }`}
      >
        <div className="pointer-events-auto flex flex-wrap items-center justify-between gap-1.5 rounded-xl border border-white/15 bg-slate-900/80 px-2 py-1 text-[11px] text-white backdrop-blur-md">
          {/* 6-Step Stepper */}
          <div
            role="group"
            aria-label="ขั้นตอนการประชุมสภากูรู"
            className="flex flex-wrap items-center gap-1"
          >
            {ROUNDTABLE_STEPPER_STEPS.map((step, idx) => {
              const isActive = choreography.activeStepIndex === idx
              const isPast = choreography.activeStepIndex > idx
              return (
                <button
                  key={step.id}
                  type="button"
                  onClick={() => {
                    setDemoAutoPlay(false)
                    setDemoStepIndex(idx)
                  }}
                  title={step.description}
                  className={`rounded-lg border px-1.5 py-0.5 text-[11px] font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400 ${
                    isActive
                      ? 'border-sky-400 bg-sky-500 text-white shadow-sm'
                      : isPast
                        ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25'
                        : 'border-white/10 bg-white/5 text-slate-300 hover:bg-white/15 hover:text-white'
                  }`}
                >
                  <span className={isActive ? 'inline' : 'hidden xl:inline'}>
                    {step.shortLabel}
                  </span>
                  <span className={isActive ? 'hidden' : 'inline xl:hidden'}>
                    {step.stepNumber}
                  </span>
                </button>
              )
            })}
          </div>

          {/* Right HUD Info: Clock + Demo Mode + Switch to 2D */}
          <div className="flex flex-wrap items-center gap-1">
            <span className="hidden rounded-lg bg-white/10 px-2 py-0.5 font-mono text-[11px] text-sky-200 sm:inline">
              กรุงเทพฯ {clockLabel}
            </span>
            <button
              type="button"
              onClick={toggleDemoMode}
              className={`inline-flex items-center gap-1 rounded-lg border px-2 py-0.5 text-[11px] font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400 ${
                choreography.isDemoActive
                  ? 'border-amber-300/70 bg-amber-500/25 text-amber-100 hover:bg-amber-500/35'
                  : 'border-white/15 bg-white/10 text-slate-100 hover:bg-white/20'
              }`}
            >
              {choreography.isDemoActive ? (
                <>
                  <PauseIcon className="h-3 w-3" />
                  <span>กลับ<span className="max-md:hidden">ไปดูงานจริง</span></span>
                </>
              ) : (
                <>
                  <PlayIcon className="h-3 w-3" />
                  <span>โหมดสาธิต</span>
                </>
              )}
            </button>
            {onSwitchTo2D && !fullViewport && (
              <button
                type="button"
                onClick={onSwitchTo2D}
                title="สลับกลับเป็นมุมมองการ์ด 2D ปกติ"
                className="rounded-lg border border-white/15 bg-white/10 px-2 py-0.5 text-[11px] font-semibold text-slate-100 transition-colors hover:bg-white/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400"
              >
                🪪 มุมมองปกติ
              </button>
            )}
          </div>
        </div>

        {/* Row 2: Compact Pill Toggles matching Reference HUD */}
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="pointer-events-auto flex flex-wrap items-center gap-1">
            {onToggleContextGuide && (
              <button
                type="button"
                aria-pressed={showContextGuide}
                onClick={onToggleContextGuide}
                className={`${fullViewport ? 'max-md:hidden ' : ''}rounded-full border px-2.5 py-0.5 text-[11px] font-semibold backdrop-blur-md transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400 ${
                  showContextGuide
                    ? 'border-sky-300 bg-sky-500 text-white'
                    : 'border-white/15 bg-slate-900/70 text-slate-200 hover:bg-slate-800/85'
                }`}
              >
                แผงข้อมูล
              </button>
            )}
            <button
              type="button"
              aria-pressed={showNameplates}
              onClick={() => setShowNameplates((v) => !v)}
              className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold backdrop-blur-md transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400 ${
                showNameplates
                  ? 'border-sky-300 bg-sky-500 text-white'
                  : 'border-white/15 bg-slate-900/70 text-slate-200 hover:bg-slate-800/85'
              }`}
            >
              ป้ายชื่อ
            </button>
            <button
              type="button"
              aria-pressed={showBubbles}
              onClick={() => setShowBubbles((v) => !v)}
              className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold backdrop-blur-md transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400 ${
                showBubbles
                  ? 'border-sky-300 bg-sky-500 text-white'
                  : 'border-white/15 bg-slate-900/70 text-slate-200 hover:bg-slate-800/85'
              }`}
            >
              คำพูดลอย
            </button>
            {onToggleVoiceEnabled && (
              <button
                type="button"
                aria-pressed={voiceEnabled}
                onClick={() => onToggleVoiceEnabled(!voiceEnabled)}
                className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold backdrop-blur-md transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400 ${
                  voiceEnabled
                    ? 'border-sky-300 bg-sky-500 text-white'
                    : 'border-white/15 bg-slate-900/70 text-slate-200 hover:bg-slate-800/85'
                }`}
              >
                {voiceEnabled ? (
                  <VolumeOnIcon className="h-3 w-3" />
                ) : (
                  <VolumeOffIcon className="h-3 w-3" />
                )}
                <span className="max-md:sr-only">เสียงพูด</span>
              </button>
            )}
          </div>

          <div className="pointer-events-auto flex flex-wrap items-center gap-1">
            {fullViewport && (
              <span className="hidden rounded-full border border-white/10 bg-slate-900/55 px-2.5 py-0.5 text-[11px] font-medium text-slate-200 backdrop-blur-md xl:inline-flex">
                ลากหมุน · ซูม · คลิกตัวละคร @แท็กถาม
              </span>
            )}
            {focusSpeakerId && metasById[focusSpeakerId] && (
              <button
                type="button"
                onClick={() => setFocusSpeakerId(null)}
                title="กลับไปมุมกล้องเดิม (Esc)"
                className="rounded-full border border-amber-300/70 bg-amber-500/25 px-2.5 py-0.5 text-[11px] font-semibold text-amber-50 backdrop-blur-md transition-colors hover:bg-amber-500/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400"
              >
                กำลังดู {metasById[focusSpeakerId]!.shortName} ✕
              </button>
            )}
            <button
              type="button"
              aria-pressed={highQuality}
              onClick={() => setHighQuality((v) => !v)}
              title="เพิ่มความคมและแสงฟุ้ง ใช้การ์ดจอมากขึ้น"
              className={`hidden rounded-full border px-2.5 py-0.5 sm:inline-flex text-[11px] font-semibold backdrop-blur-md transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400 ${
                highQuality
                  ? 'border-sky-300 bg-sky-500 text-white'
                  : 'border-white/15 bg-slate-900/70 text-slate-100 hover:bg-slate-800/90'
              }`}
            >
              ภาพคมสูง
            </button>
            <button
              type="button"
              onClick={cycleCameraMode}
              title="สลับมุมกล้อง 3D"
              className={`${focusSpeakerId ? 'max-md:hidden ' : ''}rounded-full border border-white/15 bg-slate-900/70 px-2.5 py-0.5 text-[11px] font-semibold text-slate-100 backdrop-blur-md transition-colors hover:bg-slate-800/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400`}
            >
              📷 {cameraModeLabel}
            </button>
            <button
              type="button"
              onClick={() => setLightingMode(nextLightingMode)}
              title="สลับแสงห้อง สาย / เย็น / กลางคืน"
              className="inline-flex items-center gap-1 rounded-full border border-white/15 bg-slate-900/70 px-2.5 py-0.5 text-[11px] font-semibold text-slate-100 backdrop-blur-md transition-colors hover:bg-slate-800/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400"
            >
              <SunIcon className="h-3 w-3 text-amber-300" />
              <span className="max-md:sr-only">{STAGE_LIGHTING[lightingMode].label}</span>
            </button>
            {onToggleExpanded && !fullViewport && (
              <button
                type="button"
                onClick={onToggleExpanded}
                title={isExpanded ? 'ย่อความสูงเวที' : 'ขยายเวที 3D เต็มตา'}
                className="inline-flex items-center gap-1 rounded-full border border-white/15 bg-slate-900/70 px-2.5 py-0.5 text-[11px] font-semibold text-slate-100 backdrop-blur-md transition-colors hover:bg-slate-800/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400"
              >
                {isExpanded ? (
                  <>
                    <CompactLayoutIcon className="h-3 w-3" />
                    <span>ย่อ</span>
                  </>
                ) : (
                  <>
                    <ExpandIcon className="h-3 w-3" />
                    <span>ขยาย</span>
                  </>
                )}
              </button>
            )}
          </div>
        </div>
      </div>

      {/* BOTTOM HUD CAPTION: Controls hint + Lighting Status (avoid floating bottom composer in fullViewport) */}
      {!fullViewport ? (
        <div className="pointer-events-none absolute inset-x-0 bottom-0 flex items-center justify-between gap-2 p-2">
          <span className="rounded-lg bg-slate-900/65 px-2.5 py-1 text-[11px] font-medium text-slate-200 backdrop-blur-sm">
            ลากเพื่อหมุน · เลื่อนเพื่อซูม · คลิกตัวละครเพื่อ @แท็กถาม · คลิกโต๊ะเพื่อดูกรอบคิด
          </span>
          {choreography.isDemoActive && (
            <span className="rounded-lg border border-amber-400/50 bg-amber-500/20 px-2 py-0.5 text-[11px] font-semibold text-amber-200 backdrop-blur-sm">
              ● โหมดสาธิต
            </span>
          )}
        </div>
      ) : (
        choreography.isDemoActive && (
          <div className="pointer-events-none absolute right-[176px] top-[122px] hidden md:flex justify-end">
            <span className="rounded-full border border-amber-400/50 bg-amber-500/25 px-2.5 py-0.5 text-[11px] font-semibold text-amber-100 backdrop-blur-md">
              ● กำลังสาธิตขั้นตอนสภากูรู
            </span>
          </div>
        )
      )}
    </div>
  )
}
