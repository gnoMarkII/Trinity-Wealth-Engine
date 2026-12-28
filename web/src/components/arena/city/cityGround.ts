import * as THREE from 'three'
import { mergeStaticMeshes } from '../../roundtable/stageMeshMerge'
import { add, ball, box, cylinder, facade, glowing, matte, painted, scatter, seededRandom, TAU } from './cityKit'

const ISLAND = 62
const SPOKES = Array.from({ length: 7 }, (_, i) => ((i + 0.5) / 7) * TAU + 0.2)
const WHEEL = { x: 38.3, z: 30.4 }
const CARS = 220

export interface CityGround {
  /** Building walls, whose windows light up after dark */
  walls: THREE.MeshStandardMaterial[]
  /** What the airship carries; null for the name of the arena */
  setHeadline: (text: string | null) => void
  animate: (seconds: number) => void
}

/** The island, its streets and everything that is only scenery. */
export function buildGround(scene: THREE.Scene): CityGround {
  const rnd = seededRandom(7)
  const still = new THREE.Group()
  scene.add(still)
  addStreets(still)
  addBridge(still)
  const wheel = addWheel(scene, still)
  addPlaza(still)
  mergeStaticMeshes(still)
  addTrees(scene, rnd)
  const walls = addSkyline(scene, rnd)
  const drive = addTraffic(scene, rnd)
  const { ship, write } = addAirship(scene)

  return {
    walls,
    setHeadline: write,
    animate: (s) => {
      drive(s)
      wheel.rotation.z = s * 0.14
      const angle = s * 0.055 + 1
      ship.position.set(Math.sin(angle) * 47, 60 + Math.sin(s * 0.5), Math.cos(angle) * 47)
      ship.rotation.y = angle
    },
  }
}

function addStreets(root: THREE.Group): void {
  add(root, cylinder(ISLAND, ISLAND + 3, 3.2, 96), matte('#6d6473', { roughness: 0.95 }), [0, -1.6, 0])
  add(root, cylinder(ISLAND - 1.5, ISLAND - 1.5, 0.3, 96), matte('#4f7a52', { roughness: 1 }), [0, 0.05, 0])
  const road = matte('#37333f', { roughness: 0.85 })
  const disc = (inner: number, outer: number, material: THREE.Material, y: number) => {
    add(root, new THREE.RingGeometry(inner, outer, 96), material, [0, y, 0], [-Math.PI / 2, 0, 0]).castShadow = false
  }
  disc(15.5, 32.5, matte('#b9aea8', { roughness: 0.8 }), 0.22)
  disc(12.6, 15.5, road, 0.25)
  disc(32.5, 36, road, 0.25)
  disc(55.5, 58, road, 0.25)
  disc(0, 12.6, matte('#cdbfb4', { roughness: 0.9 }), 0.24)
  for (const angle of SPOKES) {
    add(root, box(2.6, 0.06, 43), road, [Math.sin(angle) * 36.5, 0.25, Math.cos(angle) * 36.5], [0, angle, 0]).castShadow = false
  }
  const kerb = glowing('#ffcf9a', 1.2)
  for (const radius of [12.6, 15.5, 32.5, 36, 55.5, 58]) {
    add(root, new THREE.TorusGeometry(radius, 0.06, 6, 120), kerb, [0, 0.3, 0], [Math.PI / 2, 0, 0], false)
  }
}

function addPlaza(root: THREE.Group): void {
  add(root, cylinder(8.5, 9, 0.5, 64), matte('#7d6f86', { roughness: 0.85 }), [0, 0.45, 0])
  const edge = glowing('#ff9a78', 1.8)
  for (const radius of [8.5, 5.6]) add(root, new THREE.TorusGeometry(radius, 0.09, 8, 90), edge, [0, 0.72, 0], [Math.PI / 2, 0, 0], false)
  const stone = matte('#e8dfd6', { roughness: 0.5 })
  add(root, cylinder(4.4, 4.6, 0.9, 40), stone, [0, 1.1, 0])
  add(root, cylinder(4, 4, 0.1, 40), matte('#4fc3d9', { roughness: 0.08, metalness: 0.4 }), [0, 1.52, 0])
  add(root, cylinder(0.4, 0.7, 4, 16), stone, [0, 3, 0])
  const gold = matte('#f0b64a', { metalness: 0.9, roughness: 0.22 })
  add(root, ball(1.4), gold, [0, 6, 0])
  for (const tilt of [0.5, 1.6]) add(root, new THREE.TorusGeometry(2.2, 0.1, 8, 50), gold, [0, 6, 0], [tilt, tilt, 0])
}

function addSkyline(scene: THREE.Scene, rnd: () => number): THREE.MeshStandardMaterial[] {
  const spots: { x: number; z: number; size: number; angle: number; radius: number }[] = []
  for (let i = 0; i < 4000 && spots.length < 560; i += 1) {
    const radius = 37.5 + rnd() * 22.8
    const angle = rnd() * TAU
    const size = 1.5 + rnd() * 1.5
    const x = Math.sin(angle) * radius
    const z = Math.cos(angle) * radius
    const onRing = radius > 54 && radius < 59.3
    const onSpoke = SPOKES.some((spoke) => {
      const apart = Math.abs(Math.atan2(Math.sin(angle - spoke), Math.cos(angle - spoke)))
      return Math.sin(Math.min(apart, 1.5)) * radius < 1.6 + size * 0.75
    })
    const underWheel = Math.hypot(x - WHEEL.x, z - WHEEL.z) < 9
    if (onRing || onSpoke || underWheel || spots.some((s) => Math.hypot(s.x - x, s.z - z) < (s.size + size) * 0.72)) continue
    spots.push({ x, z, size, angle, radius })
  }

  const tints = ['#ffffff', '#e8d3c8', '#cfd8e8', '#d8c8dd', '#f1e2c6'].map((c) => new THREE.Color(c))
  const kinds = [
    { height: 2.4, columns: 3, rows: 3 },
    { height: 4.4, columns: 3, rows: 6 },
    { height: 7.2, columns: 4, rows: 11 },
  ].map((kind) => ({ ...kind, spots: [] as typeof spots }))
  for (const spot of spots) kinds[spot.radius > 52 ? 0 : rnd() < 0.34 ? 2 : rnd() < 0.6 ? 1 : 0]!.spots.push(spot)

  return kinds.map(({ height, columns, rows, spots: own }) => {
    const wall = facade(
      { columns, rows, wall: '#a99fae', glass: '#54506a', lit: ['#ffd9a0', '#ffc27a', '#fff0d0', '#bfe0ff'] },
      rnd,
      { roughness: 0.55, metalness: 0.15, envMapIntensity: 0.7 },
    )
    const houses = scatter(scene, box(1, 1, 1), wall, own.length, (copy, i) => {
      const { x, z, size, angle } = own[i]!
      const tall = height * (0.8 + rnd() * 0.45)
      copy.position.set(x, tall / 2 + 0.2, z)
      copy.rotation.set(0, angle, 0)
      copy.scale.set(size, tall, size)
    })
    own.forEach((_, i) => houses.setColorAt(i, tints[Math.floor(rnd() * tints.length)]!))
    houses.castShadow = houses.receiveShadow = true
    return wall
  })
}

function addTrees(scene: THREE.Scene, rnd: () => number): void {
  const inner = 90
  const trees = Array.from({ length: 300 }, (_, i) => ({
    angle: i < inner ? (i / inner) * TAU : rnd() * TAU,
    radius: i < inner ? 16.4 : 59 + rnd() * 1.2,
    size: i < inner ? 1 : 0.7 + rnd() * 0.6,
  }))
  const leaves = matte('#4f9a5b', { roughness: 1, flatShading: true })
  scatter(scene, cylinder(0.12, 0.16, 1, 6), matte('#6b4a35'), trees.length, (copy, i) => {
    const { angle, radius } = trees[i]!
    copy.position.set(Math.sin(angle) * radius, 0.7, Math.cos(angle) * radius)
  })
  scatter(scene, new THREE.IcosahedronGeometry(0.75, 1), leaves, trees.length, (copy, i) => {
    const { angle, radius, size } = trees[i]!
    copy.position.set(Math.sin(angle) * radius, 1.5, Math.cos(angle) * radius)
    copy.scale.set(size, size * 1.2, size)
  }).castShadow = true
}

function addBridge(root: THREE.Group): void {
  const bridge = new THREE.Group()
  bridge.rotation.y = SPOKES[3]!
  root.add(bridge)
  const steel = matte('#d8543f', { roughness: 0.5, metalness: 0.2 })
  add(bridge, box(4, 0.5, 190), matte('#4a4452'), [0, 0.1, 156])
  for (const z of [90, 140]) {
    for (const x of [-2.2, 2.2]) add(bridge, box(0.7, 24, 0.9), steel, [x, 9, z])
    for (const y of [7, 14, 20.5]) add(bridge, box(5, 0.7, 0.8), steel, [0, y, z])
  }
  const cable = (z: number) =>
    z < 90
      ? 3 + 18 * ((z - 62) / 28) ** 1.6
      : z < 140
        ? 3.5 + 17.5 * ((z - 115) / 25) ** 2
        : 3 + 18 * Math.max(0, (168 - z) / 28) ** 1.6
  for (const x of [-2.2, 2.2]) {
    const curve = Array.from({ length: 36 }, (_, i) => new THREE.Vector3(x, cable(62 + i * 3), 62 + i * 3))
    add(bridge, new THREE.TubeGeometry(new THREE.CatmullRomCurve3(curve), 90, 0.12, 5), steel, [0, 0, 0], [0, 0, 0], false)
    for (let z = 65; z <= 165; z += 5) add(bridge, box(0.07, cable(z), 0.07), steel, [x, cable(z) / 2, z], [0, 0, 0], false)
  }
  const lamp = glowing('#ffd6a0', 2.2)
  for (let z = 62; z < 168; z += 6) for (const x of [-2, 2]) add(bridge, new THREE.OctahedronGeometry(0.22), lamp, [x, 1.3, z], [0, 0, 0], false)
}

function addWheel(scene: THREE.Scene, still: THREE.Group): THREE.Group {
  const turn = 2.3
  const steel = matte('#eeeeee')
  const legs = new THREE.Group()
  legs.position.set(WHEEL.x, 0, WHEEL.z)
  legs.rotation.y = turn
  still.add(legs)
  for (const z of [-1.5, 1.5]) for (const side of [-1, 1]) add(legs, cylinder(0.2, 0.28, 10.6, 8), steel, [side * 2.2, 4.7, z], [0, 0, side * 0.44])

  const stand = new THREE.Group()
  stand.position.set(WHEEL.x, 9.5, WHEEL.z)
  stand.rotation.y = turn
  const wheel = new THREE.Group()
  stand.add(wheel)
  scene.add(stand)
  const rim = glowing('#ff7fb2', 1.6)
  for (const z of [-0.8, 0.8]) add(wheel, new THREE.TorusGeometry(8, 0.14, 6, 70), rim, [0, 0, z], [0, 0, 0], false)
  const cabins = ['#ffd34d', '#7fe3ff', '#ff8a66', '#b69bff'].map((c) => glowing(c, 1.2))
  for (let i = 0; i < 16; i += 1) {
    const angle = (i / 16) * TAU
    if (i < 8) add(wheel, box(0.09, 16, 0.09), steel, [0, 0, 0], [0, 0, angle], false)
    add(wheel, ball(0.62), cabins[i % 4]!, [Math.sin(angle) * 8, Math.cos(angle) * 8, 0], [0, 0, 0], false)
  }
  mergeStaticMeshes(wheel)
  return wheel
}

/** Splits a headline into at most two lines of about the same length. */
export function twoLines(text: string): string[] {
  const words = text.split(' ')
  if (words.length < 2 || text.length < 14) return [text]
  const longest = (at: number) => Math.max(words.slice(0, at).join(' ').length, words.slice(at).join(' ').length)
  let best = 1
  for (let at = 2; at < words.length; at += 1) if (longest(at) < longest(best)) best = at
  return [words.slice(0, best).join(' '), words.slice(best).join(' ')]
}

const HEADLINE_LENGTH = 48

function addAirship(scene: THREE.Scene): { ship: THREE.Group; write: (text: string | null) => void } {
  const ship = new THREE.Group()
  const draw = (ctx: CanvasRenderingContext2D, lines: string[]) => {
    ctx.fillStyle = '#fff4e6'
    ctx.setTransform(2, 0, 0, 2, 0, 0)
    ctx.fillRect(0, 0, 1024, 256)
    ctx.fillStyle = '#ff7a55'
    ctx.fillRect(0, 0, 1024, 34)
    ctx.fillRect(0, 222, 1024, 34)
    ctx.fillStyle = '#2b1d45'
    const font = (size: number) => `700 ${size}px 'Plus Jakarta Sans', 'Noto Sans Thai', sans-serif`
    ctx.font = font(72)
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    // More than this bends out of sight at the ends of the hull
    const size = Math.min(72, 72 * (360 / Math.max(...lines.map((line) => ctx.measureText(line).width))))
    ctx.font = font(size)
    for (const x of [256, 768]) lines.forEach((line, i) => ctx.fillText(line, x, 130 + (i - (lines.length - 1) / 2) * size * 1.3))
  }
  const banner = painted(2048, 512, (ctx) => draw(ctx, ['STOCK ARENA']))
  const hull = matte('#fff', { map: banner, roughness: 0.45, emissive: '#fff', emissiveMap: banner, emissiveIntensity: 0.25 })
  add(ship, new THREE.SphereGeometry(1, 40, 24), hull).scale.set(9, 3.1, 3.1)
  add(ship, new THREE.CapsuleGeometry(0.7, 2.6, 6, 14), matte('#3a3050'), [0, -3.5, 0], [0, 0, Math.PI / 2])
  const fin = matte('#ff7a55')
  add(ship, box(2.6, 7, 0.2), fin, [-7.7, 0, 0])
  add(ship, box(2.6, 0.2, 7), fin, [-7.7, 0, 0])
  scene.add(ship)
  let shown: string | null = null
  return {
    ship,
    write: (text) => {
      const ctx = (banner.image as HTMLCanvasElement).getContext('2d')
      if (text === shown || !ctx) return
      shown = text
      const short = text && text.length > HEADLINE_LENGTH ? `${text.slice(0, HEADLINE_LENGTH - 1)}…` : text
      draw(ctx, short ? twoLines(short) : ['STOCK ARENA'])
      banner.needsUpdate = true
    },
  }
}

function addTraffic(scene: THREE.Scene, rnd: () => number): (seconds: number) => void {
  const routes = Array.from({ length: CARS }, (_, i) => {
    const way = rnd() < 0.5 ? 1 : -1
    const ring = [14, 34.2, 56.7][i % 5]
    return {
      ring: ring ? ring + way * 0.62 : null,
      spoke: SPOKES[i % SPOKES.length]!,
      lane: way * 0.65,
      start: rnd() * 40,
      speed: way * (3 + rnd() * 3),
      way,
    }
  })
  const place = (copy: THREE.Object3D, i: number, seconds: number) => {
    const { ring, spoke, lane, start, speed } = routes[i]!
    if (ring) {
      const angle = start + (seconds * speed) / ring
      copy.position.set(Math.sin(angle) * ring, 0.45, Math.cos(angle) * ring)
      copy.rotation.set(0, angle + Math.PI / 2, 0)
      return
    }
    const along = 15.5 + ((((start + seconds * speed) % 40) + 40) % 40)
    copy.position.set(Math.sin(spoke) * along + Math.cos(spoke) * lane, 0.45, Math.cos(spoke) * along - Math.sin(spoke) * lane)
    copy.rotation.set(0, spoke, 0)
  }
  const cars = scatter(scene, box(0.42, 0.3, 1), new THREE.MeshBasicMaterial(), CARS, (copy, i) => place(copy, i, 0))
  const lights = [new THREE.Color('#fff0cc').multiplyScalar(2.4), new THREE.Color('#ff3b30').multiplyScalar(2.2)]
  routes.forEach(({ way }, i) => cars.setColorAt(i, lights[way > 0 ? 0 : 1]!))

  const copy = new THREE.Object3D()
  return (seconds) => {
    routes.forEach((_, i) => {
      place(copy, i, seconds)
      copy.updateMatrix()
      cars.setMatrixAt(i, copy.matrix)
    })
    cars.instanceMatrix.needsUpdate = true
  }
}
