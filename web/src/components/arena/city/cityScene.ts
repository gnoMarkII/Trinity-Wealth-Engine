import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js'
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js'
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js'
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js'
import { floorLabel, heightScale, INDEX_LABEL, WORDS_LABEL, type CityModel } from './cityData'
import { buildGround } from './cityGround'
import { add, disposeTree, glowing, swing, TAU } from './cityKit'
import { CUP_ROOM, Fireworks } from './cityPrize'
import { buildSky, type CityMood } from './citySky'
import { Talk, type Talker } from './cityTalk'
import { PLOTS, Tower } from './cityTowers'

export interface LabelSpot {
  x: number
  y: number
  /** Nearer labels go on top */
  order: number
}

export interface CityEvents {
  /** A tower was clicked */
  onSelect: (id: string) => void
  /** The graphics card gave up on the page */
  onLost: () => void
  /** `key` is a tower id, INDEX_LABEL, WORDS_LABEL or a floorLabel; null hides the label */
  onPlace: (key: string, spot: LabelSpot | null) => void
}

/** Pixels at the edges of the picture that something else covers */
export interface Covered {
  top: number
  right: number
  bottom: number
}

export interface City {
  /** Keeps the city in the middle of what can be seen */
  setCovered: (covered: Covered) => void
  setData: (model: CityModel) => void
  select: (id: string | null) => void
  /** Puts the AI contestants on the stage above the city; a speaker of null ends their debate */
  talk: (talkers: Talker[], speaker: string | null) => void
  setMood: (mood: CityMood) => void
  /** The latest event, written on the banner under the airship */
  setHeadline: (text: string | null) => void
  zoom: (closer: boolean) => void
  dispose: () => void
}

const SHARPEST = 1.5
const BLURRIEST = 0.7
/** Slower than this many seconds a frame, the picture gets fewer pixels */
const SLOW_FRAME = 0.03
const FRAMES_MEASURED = 60
const TALLEST_CROWN = 13.5 + CUP_ROOM.season
/** Direction of the first tower from the middle, in radians */
const FIRST_PLOT = 0.35
const NEAREST = 22
const FARTHEST = 260
/** Half the height of the picture, one unit away from the camera */
const HALF_VIEW = Math.tan(THREE.MathUtils.degToRad(21))
const FROM = new THREE.Vector3(55, 24, -67).normalize()
/** Room in pixels that the label of a tower takes */
const LABEL = { width: 158, height: 35 }
const SMALL_LABEL = { width: 122, height: 25 }

/** `still` draws only when something changes, for people who asked for less motion. */
export function createCity(host: HTMLElement, events: CityEvents, still: boolean): City {
  const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' })
  const canvas = renderer.domElement
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = THREE.PCFShadowMap
  renderer.shadowMap.autoUpdate = false
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  canvas.setAttribute('aria-hidden', 'true')
  canvas.style.cssText = 'display:block;width:100%;height:100%;cursor:grab'
  host.appendChild(canvas)

  const scene = new THREE.Scene()
  const camera = new THREE.PerspectiveCamera(42, 1, 1, 1200)
  const controls = new OrbitControls(camera, canvas)
  Object.assign(controls, {
    enableDamping: !still, dampingFactor: 0.06, enablePan: false, minDistance: NEAREST, maxDistance: FARTHEST, minPolarAngle: 0.25, maxPolarAngle: 1.5,
    autoRotate: !still, autoRotateSpeed: 0.35,
  })

  const towers = new Map<string, Tower>()
  const talk = new Talk(scene, still)
  const ground = buildGround(scene)
  const party = still ? null : new Fireworks(scene)
  const partyAt = new THREE.Vector3()
  const sky = buildSky(scene, renderer, () => [...ground.walls, ...[...towers.values()].flatMap((tower) => tower.walls)])

  const ring = new THREE.Group()
  add(ring, new THREE.TorusGeometry(PLOTS, 0.16, 8, 200), glowing('#ffffff', 2.2), [0, 0, 0], [Math.PI / 2, 0, 0], false)
  const veil = new THREE.MeshBasicMaterial({ color: '#fff', transparent: true, opacity: 0.08, side: THREE.DoubleSide, depthWrite: false })
  add(ring, new THREE.CylinderGeometry(PLOTS, PLOTS, 1.2, 100, 1, true), veil, [0, 0, 0], [0, 0, 0], false)
  ring.visible = false
  scene.add(ring)
  let ringHeight = 0
  let hasIndex = false

  const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 2 }))
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.4, 0.55, 1.05)
  const output = new OutputPass()
  composer.addPass(new RenderPass(scene, camera))
  composer.addPass(bloom)
  composer.addPass(output)

  let width = 1
  let height = 1
  let sharpness = Math.min(window.devicePixelRatio || 1, SHARPEST)
  let covered: Covered = { top: 0, right: 0, bottom: 0 }
  /** How far the middle of the picture is moved, which follows `covered` */
  const shift = { x: 0, y: 0 }
  const aim = () => camera.setViewOffset(width, height, shift.x, shift.y, width, height)
  const free = () => ({
    width: Math.max(width * 0.3, width - covered.right),
    height: Math.max(height * 0.3, height - covered.top - covered.bottom),
  })
  /** Distance from which this much of the city fits into the free part of the picture */
  const farEnough = (wide: number, tall: number) =>
    Math.max(wide * (height / free().width), tall * (height / free().height)) / (2 * HALF_VIEW)
  const resize = () => {
    width = Math.max(1, host.clientWidth)
    height = Math.max(1, host.clientHeight)
    composer.setPixelRatio(sharpness)
    renderer.setPixelRatio(sharpness)
    renderer.setSize(width, height, false)
    composer.setSize(width, height)
    aim()
  }

  // Camera
  let selected: string | null = null
  let flight: { from: THREE.Vector3; aimFrom: THREE.Vector3; to: THREE.Vector3; aimTo: THREE.Vector3; done: number; seconds: number; around: boolean } | null = null
  let seated = false
  const flyTo = (to: THREE.Vector3, aimTo: THREE.Vector3, seconds: number, around = false) => {
    if (still) {
      camera.position.copy(to)
      controls.target.copy(aimTo)
      controls.update()
    } else flight = { from: camera.position.clone(), aimFrom: controls.target.clone(), to, aimTo, done: 0, seconds, around }
  }
  /** Top of the tallest tower there will be during a replay */
  let ceiling = 0
  const tallest = () => Math.max(ceiling, ...[...towers.values()].map((tower) => tower.finalRoof + tower.crownHeight))
  const highest = () => Math.max(tallest(), talk.top)
  let framed = 0
  const showCity = (seconds: number) => {
    framed = highest()
    const middle = new THREE.Vector3(0, framed * 0.42, 0)
    flyTo(FROM.clone().multiplyScalar(Math.min(FARTHEST, farEnough(78, framed + 24))).add(middle), middle, seconds)
  }
  const showTower = (tower: Tower) => {
    const top = tower.finalRoof + tower.crownHeight + 3
    const away = Math.max(34, farEnough(30, top))
    const { x, z } = tower.group.position
    const angle = Math.atan2(x, z) + 0.35
    flyTo(new THREE.Vector3(Math.sin(angle) * (PLOTS + away), top * 0.6 + 4, Math.cos(angle) * (PLOTS + away)), new THREE.Vector3(x, top * 0.47, z), 1.7)
  }
  const look = (seconds: number) => {
    const tower = selected ? towers.get(selected) : undefined
    const seat = talk.seat
    const was = seated
    seated = seat != null
    controls.autoRotate = !still && !tower && !seat
    if (seat) flyTo(seat.from.multiplyScalar(Math.max(15, farEnough(12, 12))).add(seat.aim), seat.aim, 1.8, was)
    else if (tower) showTower(tower)
    else showCity(seconds)
  }

  // Labels
  const at = new THREE.Vector3()
  const side = new THREE.Vector3()
  const spotAt = (x: number, y: number, z: number): LabelSpot | null => {
    at.set(x, y, z)
    const order = 1000 - Math.round(at.distanceTo(camera.position))
    at.project(camera)
    const spot = { x: ((at.x + 1) / 2) * width, y: ((1 - at.y) / 2) * height, order }
    return at.z < 1 && spot.x > 0 && spot.x < width - covered.right && spot.y > 0 && spot.y < height - covered.bottom ? spot : null
  }
  const place = (key: string, x: number, y: number, z: number) => events.onPlace(key, spotAt(x, y, z))
  /** How far each label is pushed up so that it covers no other */
  const lifts = new Map<string, number>()
  const placeApart = (labels: { key: string; spot: LabelSpot }[], step: number) => {
    const done: { x: number; y: number }[] = []
    // With the details along the bottom there is less room, and the title reaches across the top
    const narrow = covered.bottom > 0
    const size = narrow ? SMALL_LABEL : LABEL
    // From the lowest up, as they only ever move up
    for (const { key, spot } of labels.sort((a, b) => b.spot.y - a.spot.y)) {
      let y = spot.y
      for (const other of [...done].sort((a, b) => b.y - a.y)) {
        if (Math.abs(other.x - spot.x) < size.width && Math.abs(other.y - y) < size.height) y = other.y - size.height
      }
      if (narrow && y < covered.top + size.height / 2) {
        events.onPlace(key, null)
        continue
      }
      done.push({ x: spot.x, y })
      const before = lifts.get(key) ?? 0
      const lift = before + (spot.y - y - before) * step
      lifts.set(key, lift)
      events.onPlace(key, { ...spot, y: spot.y - lift })
    }
  }
  let floorsPlaced = 0
  const placeLabels = (step: number) => {
    const apart: { key: string; spot: LabelSpot }[] = []
    const queue = (key: string, x: number, y: number, z: number) => {
      const spot = spotAt(x, y, z)
      if (spot) apart.push({ key, spot })
      else events.onPlace(key, null)
    }
    const words = talk.words
    if (words) place(WORDS_LABEL, words.x, words.y, words.z)
    else events.onPlace(WORDS_LABEL, null)
    for (const tower of towers.values()) {
      const { x, z } = tower.group.position
      if (selected || words) events.onPlace(tower.id, null)
      else queue(tower.id, x, tower.roof + tower.crownHeight, z)
    }
    if (!ring.visible || words) events.onPlace(INDEX_LABEL, null)
    else {
      // Between the two towers in front, where it covers neither
      const gap = TAU / Math.max(1, towers.size)
      const middle = FIRST_PLOT + gap / 2
      const angle = Math.round((Math.atan2(camera.position.x, camera.position.z) - middle) / gap) * gap + middle
      queue(INDEX_LABEL, Math.sin(angle) * PLOTS, ring.position.y, Math.cos(angle) * PLOTS)
    }
    placeApart(apart, step)
    const tower = selected ? towers.get(selected) : undefined
    let floors = 0
    if (tower) {
      side.set(1, 0, 0).applyQuaternion(camera.quaternion).multiplyScalar(6)
      for (let y = tower.floorMiddle(floors); y != null; y = tower.floorMiddle(floors)) {
        place(floorLabel(floors), tower.group.position.x + side.x, y, tower.group.position.z + side.z)
        floors += 1
      }
    }
    for (let i = floors; i < floorsPlaced; i += 1) events.onPlace(floorLabel(i), null)
    floorsPlaced = floors
  }

  // Drawing
  let raf = 0
  let onScreen = true
  let last = 0
  let clock = 0
  let frame = 0
  let fresh = true
  let measured = 0
  let spent = 0
  const keepUp = (seconds: number) => {
    // A long pause is a hidden tab, not a slow card
    if (seconds <= 0 || seconds > 0.5) return
    spent += seconds
    measured += 1
    if (measured < FRAMES_MEASURED) return
    if (spent / measured > SLOW_FRAME && sharpness > BLURRIEST) {
      sharpness = Math.max(BLURRIEST, sharpness * 0.8)
      resize()
    }
    measured = spent = 0
  }
  const draw = (time: number) => {
    raf = 0
    const passed = last ? (time - last) / 1000 : 0
    last = time
    const dt = Math.min(0.05, passed)
    if (!still) {
      keepUp(passed)
      clock += dt
    }
    const at1 = still || fresh
    const step = (speed: number) => (at1 ? 1 : 1 - Math.exp(-dt * speed))
    frame += 1
    renderer.shadowMap.needsUpdate = at1 || frame % 4 === 1
    sky.mirror(at1 || frame % 3 === 0)
    sky.advance(step(2.6))
    sky.animate(clock)
    ground.animate(clock)
    talk.advance(step(5))
    if (!still) talk.animate(clock, dt)
    for (const tower of towers.values()) {
      tower.advance(step(5))
      if (!still) tower.animate(clock)
    }
    const winner = [...towers.values()].find((tower) => tower.cup === 'season')
    if (winner) partyAt.copy(winner.group.position).setY(winner.roof + winner.crownHeight)
    party?.advance(clock, winner && !talk.seat ? partyAt : null)
    // With its floors pulled apart a tower is taller than its return, so the ring would mislead
    ring.visible = hasIndex && !selected
    ring.position.y += (ringHeight - ring.position.y) * step(5)

    const shiftX = covered.right / 2
    const shiftY = (covered.bottom - covered.top) / 2
    if (Math.abs(shiftX - shift.x) + Math.abs(shiftY - shift.y) > 0.5) {
      shift.x += (shiftX - shift.x) * step(4)
      shift.y += (shiftY - shift.y) * step(4)
      aim()
    }

    if (flight) {
      flight.done = Math.min(1, flight.done + dt / flight.seconds)
      const k = flight.done
      const eased = k < 0.5 ? 4 * k ** 3 : 1 - (-2 * k + 2) ** 3 / 2
      camera.position.lerpVectors(flight.from, flight.to, eased)
      // From one speaker to the next it goes round the stage; the straight way leads through the others
      if (flight.around) swing(camera.position, flight.from, flight.to, eased)
      controls.target.lerpVectors(flight.aimFrom, flight.aimTo, eased)
      camera.lookAt(controls.target)
      if (k >= 1) flight = null
    } else if (!still) controls.update(dt)
    camera.updateMatrixWorld()
    bloom.strength = sky.bloom()
    composer.render(dt)
    placeLabels(step(7))
    fresh = false
    if (!still) wake()
  }
  const wake = () => {
    if (!raf && onScreen) raf = requestAnimationFrame(draw)
  }

  // Input
  const ray = new THREE.Raycaster()
  let pressed: { x: number; y: number } | null = null
  const towerAt = (event: PointerEvent): string | null => {
    const rect = canvas.getBoundingClientRect()
    const point = new THREE.Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1, 1 - ((event.clientY - rect.top) / rect.height) * 2)
    ray.setFromCamera(point, camera)
    const hits = [...towers.values()].flatMap((tower) => ray.intersectObject(tower.group).slice(0, 1).map((hit) => ({ id: tower.id, far: hit.distance })))
    return hits.sort((a, b) => a.far - b.far)[0]?.id ?? null
  }
  const onDown = (event: PointerEvent) => {
    pressed = { x: event.clientX, y: event.clientY }
  }
  const onTurn = () => {
    controls.autoRotate = false
    flight = null
  }
  const onUp = (event: PointerEvent) => {
    const from = pressed
    pressed = null
    if (!from || Math.hypot(event.clientX - from.x, event.clientY - from.y) > 6) return
    const id = towerAt(event)
    if (id) events.onSelect(id)
  }
  const onCancel = () => {
    pressed = null
  }
  const onLost = (event: Event) => {
    event.preventDefault()
    events.onLost()
  }
  canvas.addEventListener('pointerdown', onDown)
  canvas.addEventListener('pointerup', onUp)
  canvas.addEventListener('pointercancel', onCancel)
  canvas.addEventListener('webglcontextlost', onLost)
  controls.addEventListener('change', wake)
  controls.addEventListener('start', onTurn)

  const sizes = new ResizeObserver(() => {
    resize()
    wake()
  })
  sizes.observe(host)
  const sight = new IntersectionObserver((entries) => {
    onScreen = entries.at(-1)?.isIntersecting ?? true
    last = 0
    wake()
  })
  sight.observe(host)

  resize()
  camera.position.set(150, 14, 40)
  showCity(4)
  wake()

  return {
    setCovered: (next) => {
      const same = next.top === covered.top && next.right === covered.right && next.bottom === covered.bottom
      if (same) return
      covered = next
      look(last ? 1.2 : 4)
      wake()
    },
    setData: (model) => {
      const scale = heightScale(model)
      const wanted = new Set(model.towers.map((tower) => tower.id))
      for (const [id, tower] of towers) {
        if (wanted.has(id)) continue
        events.onPlace(id, null)
        tower.dispose()
        towers.delete(id)
      }
      model.towers.forEach((data, i) => {
        let tower = towers.get(data.id)
        if (!tower) {
          tower = new Tower(data.id, data.color)
          towers.set(data.id, tower)
          scene.add(tower.group)
        }
        tower.stand((i / model.towers.length) * TAU + FIRST_PLOT)
        tower.show(data, scale(data.gainPct))
        tower.select(data.id === selected)
      })
      ceiling = model.range ? scale(model.range.best) + TALLEST_CROWN : 0
      talk.riseOver(tallest())
      hasIndex = model.indexGainPct != null
      ringHeight = scale(model.indexGainPct)
      // A view the user has turned is left alone unless the towers have outgrown it
      if (selected) look(2)
      else if (!talk.seat && Math.abs(highest() - framed) > 3) showCity(4)
      wake()
    },
    select: (id) => {
      if (id === selected) return
      selected = id
      for (const tower of towers.values()) tower.select(tower.id === id)
      talk.riseOver(tallest())
      look(2)
      wake()
    },
    talk: (talkers, speaker) => {
      const was = talk.seat != null
      talk.show(talkers, speaker)
      if (was || talk.seat) look(2)
      else if (!selected && Math.abs(highest() - framed) > 3) showCity(4)
      wake()
    },
    setMood: (mood) => {
      sky.setMood(mood)
      wake()
    },
    setHeadline: (text) => {
      ground.setHeadline(text)
      wake()
    },
    zoom: (closer) => {
      const offset = camera.position.clone().sub(controls.target)
      offset.setLength(THREE.MathUtils.clamp(offset.length() * (closer ? 0.78 : 1.28), NEAREST, FARTHEST))
      flyTo(offset.add(controls.target), controls.target.clone(), 0.4)
      wake()
    },
    dispose: () => {
      onScreen = false
      cancelAnimationFrame(raf)
      sizes.disconnect()
      sight.disconnect()
      controls.removeEventListener('change', wake)
      controls.removeEventListener('start', onTurn)
      controls.dispose()
      canvas.removeEventListener('pointerdown', onDown)
      canvas.removeEventListener('pointerup', onUp)
      canvas.removeEventListener('pointercancel', onCancel)
      canvas.removeEventListener('webglcontextlost', onLost)
      for (const tower of towers.values()) tower.dispose()
      talk.dispose()
      disposeTree(scene)
      sky.dispose()
      bloom.dispose()
      output.dispose()
      composer.dispose()
      renderer.dispose()
      // Also frees what the sea keeps for its mirror picture
      renderer.forceContextLoss()
      canvas.remove()
    },
  }
}
