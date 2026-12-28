import * as THREE from 'three'
import { mergeStaticMeshes } from '../../roundtable/stageMeshMerge'
import type { CityFloor, CityTower } from './cityData'
import { addEmblem } from './cityEmblems'
import { add, ball, box, cylinder, disposeTree, facade, glowing, matte, seededRandom, TAU } from './cityKit'
import { buildCup, CUP_ROOM, type Cup } from './cityPrize'

/** Distance of the towers from the middle of the city */
export const PLOTS = 24
const GROUND = 0.65
/** Gap between the floors of the tower that is being looked at */
const GAP = 1.05

type Shape = (part: number) => number

interface Style {
  square?: boolean
  sides: number
  /** Half the width of the tower, from the ground (0) to the roof (1) */
  width: Shape
  wall: (color: string) => THREE.MeshStandardMaterial
  crownHeight: number
  /** Everything above the roof line; it does not count towards the height */
  crown: (crown: THREE.Group, color: string) => ((seconds: number) => void) | undefined
}

const glass = (wall: string, pane: string, columns: number) => (color: string) =>
  facade({ columns, rows: 3, wall, glass: pane, lit: [color, color, '#ffe6bd'] }, seededRandom(23), { roughness: 0.2, metalness: 0.55 })

/** The sign of the contestant turns above the roof */
const emblem = (id: string): Style['crown'] => (crown, color) => {
  add(crown, cylinder(0.14, 0.3, 1.8, 10), matte('#ccd6da', { metalness: 0.8 }), [0, 0.9, 0])
  const sign = addEmblem(crown, id, color, [0, 4.6, 0], 1.45)
  return (s) => void (sign.rotation.y = s * 0.7)
}

const STYLES: Record<string, Style> = {
  // Wide at the foot, like a bank
  'ai-value': {
    square: true,
    sides: 4,
    crownHeight: 8.5,
    width: (part) => 4.9 - part * 0.9,
    wall: glass('#6d1f2c', '#e9a7a0', 9),
    crown: emblem('ai-value'),
  },
  // Slim and pointed
  'ai-growth': {
    sides: 24,
    crownHeight: 9,
    width: (part) => 4.9 - part * part * 2.6,
    wall: glass('#7c2a5e', '#f3b3d6', 22),
    crown: emblem('ai-growth'),
  },
  'ai-quality': {
    sides: 8,
    crownHeight: 8.5,
    width: (part) => 4.3 + Math.sin(part * Math.PI) * 0.7,
    wall: glass('#0f5266', '#a5e6f2', 24),
    crown: emblem('ai-quality'),
  },
  // Narrow in the middle
  'ai-macro': {
    sides: 40,
    crownHeight: 8.5,
    width: (part) => 3.5 + (2 * part - 1) ** 2 * 1.3,
    wall: glass('#5b4524', '#e2c793', 24),
    crown: emblem('ai-macro'),
  },
  'formula-quality': {
    sides: 6,
    crownHeight: 8,
    width: (part) => 5 - part * 1.4,
    wall: glass('#22407c', '#7db4f2', 24),
    crown: (crown, color) => {
      const gem = add(crown, new THREE.OctahedronGeometry(2.3), matte('#a9d0ff', { metalness: 0.3, roughness: 0.05, emissive: color, emissiveIntensity: 1.1, flatShading: true }), [0, 3.4, 0])
      add(crown, new THREE.TorusGeometry(3, 0.09, 8, 60), glowing(color, 2.4), [0, 3.4, 0], [1.3, 0, 0], false)
      return (s) => void (gem.rotation.y = s * 0.6)
    },
  },
  'formula-value': {
    square: true,
    sides: 4,
    crownHeight: 8,
    width: (part) => 4.7 - Math.floor(part * 2.999) * 0.75,
    wall: (color) => facade({ columns: 7, rows: 3, wall: '#e6d9bd', glass: '#4f6d66', lit: [color, '#ffe6bd', '#ffd9a0'] }, seededRandom(29), { roughness: 0.5, metalness: 0.1 }),
    crown: (crown, color) => {
      const gold = matte('#f0b64a', { metalness: 0.9, roughness: 0.22 })
      add(crown, box(5.8, 0.5, 5.8), matte('#fff6df'), [0, 0.25, 0])
      add(crown, new THREE.SphereGeometry(2.4, 32, 16, 0, TAU, 0, Math.PI / 2), gold, [0, 0.5, 0])
      add(crown, cylinder(0.08, 0.12, 2.6, 8), gold, [0, 4, 0])
      add(crown, ball(0.28), glowing(color, 3), [0, 5.4, 0], [0, 0, 0], false)
      mergeStaticMeshes(crown)
      return undefined
    },
  },
  monkey: {
    sides: 12,
    crownHeight: 13.5,
    width: (part) => 2.9 - part * 1.2,
    wall: () => matte('#7a5234', { roughness: 1, flatShading: true }),
    crown: growTree,
  },
}

const PLAIN: Style = {
  sides: 40,
  crownHeight: 8,
  width: (part) => 4.4 - Math.sin(part * Math.PI) * 0.7,
  wall: glass('#4c5673', '#8ab4d6', 24),
  crown: (crown, color) => {
    add(crown, cylinder(0.1, 0.16, 5, 8), matte('#ccd6da', { metalness: 0.8 }), [0, 2.5, 0])
    add(crown, ball(0.26), glowing(color, 3.2), [0, 5.1, 0], [0, 0, 0], false)
    return undefined
  },
}

function growTree(crown: THREE.Group): (seconds: number) => void {
  const rnd = seededRandom(31)
  const still = new THREE.Group()
  crown.add(still)
  const leaves = [matte('#3f9b4c', { roughness: 1, flatShading: true }), matte('#62b84f', { roughness: 1, flatShading: true })]
  for (let i = 0; i < 15; i += 1) {
    const angle = (i / 15) * TAU * 2.4
    const radius = i < 9 ? 3.6 : i < 14 ? 2.1 : 0
    // Kept above the roof line, so the trunk's top stays in sight
    add(still, new THREE.IcosahedronGeometry(2.4, 1), leaves[i % 2]!, [Math.sin(angle) * radius, (i < 9 ? 2.7 : 4.6) + rnd() * 0.8, Math.cos(angle) * radius])
  }
  const banana = glowing('#ffd34d', 1.8)
  for (let i = 0; i < 14; i += 1) {
    const angle = (i / 14) * TAU
    add(still, new THREE.OctahedronGeometry(0.26, 1), banana, [Math.sin(angle) * 5.6, 1.5 + Math.sin(i * 2) * 0.5, Math.cos(angle) * 5.6], [0, 0, 0], false)
  }
  mergeStaticMeshes(still)

  const monkey = new THREE.Group()
  monkey.scale.setScalar(1.25)
  crown.add(monkey)
  const fur = matte('#7b4a2c')
  const face = matte('#f0c69c')
  const eye = matte('#1c1410', { roughness: 0.2 })
  const part = (radius: number, material: THREE.Material, x: number, y: number, z: number) => add(monkey, ball(radius), material, [x, y, z])
  part(1.1, fur, 0, 0.8, 0)
  part(0.8, face, 0, 0.75, 0.42)
  part(0.95, fur, 0, 2.5, 0)
  part(0.68, face, 0, 2.38, 0.42)
  for (const side of [-1, 1]) {
    part(0.36, fur, side * 0.98, 2.6, 0)
    part(0.22, face, side * 1.02, 2.6, 0.16)
    part(0.12, eye, side * 0.27, 2.62, 1.03)
    add(monkey, new THREE.CapsuleGeometry(0.2, 1.4, 6, 10), fur, [side * 1.25, side > 0 ? 1.9 : 0.7, 0.2], [0, 0, side > 0 ? -0.6 : 0.5])
  }
  add(monkey, new THREE.TorusGeometry(0.7, 0.19, 10, 20, 2), glowing('#ffe04a', 1.2), [1.8, 3, 0.3], [0, 0, 2.2])
  add(monkey, new THREE.TorusGeometry(0.9, 0.13, 8, 24, 4), fur, [-0.9, 0.7, -0.9], [0, 0.8, 0])
  mergeStaticMeshes(monkey)
  return (s) => {
    monkey.rotation.y = Math.sin(s * 1.3) * 0.45
    monkey.position.y = 7.2 + Math.abs(Math.sin(s * 2.6)) * 0.35
  }
}

interface Storey {
  group: THREE.Group
  body: THREE.Mesh
  from: number
  share: number
}

/** One contestant's tower. Its roof line, not the crown on top, stands for the return. */
export class Tower {
  readonly group = new THREE.Group()
  readonly id: string
  /** Every other floor is darker, so that the size of each can be seen */
  readonly walls: [THREE.MeshStandardMaterial, THREE.MeshStandardMaterial]
  private readonly style: Style
  private readonly crown = new THREE.Group()
  private readonly slab: THREE.Material
  private readonly animateCrown: ((seconds: number) => void) | undefined
  private readonly storeys: Storey[] = []
  private readonly body = new THREE.Group()
  private built = ''
  private prize: { kind: Cup; cup: THREE.Group } | null = null
  private height = 0
  private wantedHeight = 0
  private open = 0
  private wantedOpen = 0

  constructor(id: string, color: string) {
    this.id = id
    this.style = STYLES[id] ?? PLAIN
    const wall = this.style.wall(color)
    const darker = wall.clone()
    darker.color.multiplyScalar(0.58)
    darker.emissive.multiplyScalar(0.6)
    this.walls = [wall, darker]
    this.slab = id === 'monkey' ? matte('#c99a5c') : glowing(color, 1.9)
    this.animateCrown = this.style.crown(this.crown, color)
    this.animateCrown?.(0)
    const base = this.style.square ? box(11.4, 0.8, 11.4) : cylinder(6.3, 6.7, 0.8, this.style.sides)
    add(this.group, base, matte('#d9cec6', { roughness: 0.5 }), [0, 0.25, 0])
    const roof = this.style.width(1) + 0.55
    const line = this.style.square ? box(roof * 2, 0.3, roof * 2) : cylinder(roof, roof, 0.3, this.style.sides)
    add(this.crown, line, glowing(color, 2.4), [0, 0, 0], [0, 0, 0], false)
    this.group.add(this.body, this.crown)
  }

  stand(angle: number): void {
    this.group.position.set(Math.sin(angle) * PLOTS, 0, Math.cos(angle) * PLOTS)
    this.group.rotation.y = angle
  }

  show(tower: CityTower, height: number): void {
    this.wantedHeight = height
    this.award(tower.cup ?? null)
    const key = JSON.stringify(tower.floors)
    if (key === this.built) return
    this.built = key
    this.build(tower.floors)
  }

  private award(kind: Cup | null): void {
    if (kind === (this.prize?.kind ?? null)) return
    if (this.prize) {
      this.prize.cup.removeFromParent()
      disposeTree(this.prize.cup)
    }
    this.prize = kind && { kind, cup: buildCup(kind) }
    if (this.prize) {
      this.prize.cup.position.y = this.style.crownHeight + 0.6
      this.crown.add(this.prize.cup)
    }
  }

  get cup(): Cup | null {
    return this.prize?.kind ?? null
  }

  select(on: boolean): void {
    this.wantedOpen = on && this.storeys.length > 1 ? 1 : 0
  }

  advance(step: number): void {
    this.height += (this.wantedHeight - this.height) * step
    this.open += (this.wantedOpen - this.open) * step
    this.storeys.forEach(({ group, body, from, share }, i) => {
      group.position.y = GROUND + from * this.solid + i * GAP * this.open
      body.scale.y = share * this.solid
    })
    this.crown.position.y = this.roof
  }

  animate(seconds: number): void {
    this.animateCrown?.(seconds)
    if (this.prize) this.prize.cup.rotation.y = seconds * 0.6
  }

  /** Height of the roof line, with the floors as far apart as they are now */
  get roof(): number {
    return this.height + this.gaps * this.open
  }

  /** Room for the crown on top of the roof line */
  get crownHeight(): number {
    return this.style.crownHeight + (this.prize ? CUP_ROOM[this.prize.kind] : 0)
  }

  /** Where the roof line is going to be */
  get finalRoof(): number {
    return this.wantedHeight + this.gaps * this.wantedOpen
  }

  floorMiddle(index: number): number | null {
    const storey = this.storeys[index]
    // A single floor has nothing to be pulled apart from
    const readable = this.open > 0.7 || this.storeys.length === 1
    return storey && readable ? storey.group.position.y + (storey.share * this.solid) / 2 : null
  }

  private get solid(): number {
    return Math.max(0.1, this.height - GROUND)
  }

  private get gaps(): number {
    return Math.max(0, this.storeys.length - 1) * GAP
  }

  private build(floors: CityFloor[] | null): void {
    for (const { group } of this.storeys) {
      for (const child of group.children) (child as THREE.Mesh).geometry.dispose()
      group.removeFromParent()
    }
    this.storeys.length = 0
    let from = 0
    const parts = floors ?? [{ share: 1 }]
    parts.forEach(({ share }, i) => {
      const group = new THREE.Group()
      const half = this.style.width(parts.length > 1 ? i / (parts.length - 1) : 0.4)
      const shape = this.style.square ? box(half * 2, 1, half * 2) : cylinder(half, half, 1, this.style.sides)
      shape.translate(0, 0.5, 0)
      // A thicker floor has more rows of windows, not taller ones
      const repeats = parts.length === 1 ? 9 : Math.max(1, Math.round(share * parts.length * 3)) / 3
      const uv = shape.getAttribute('uv')
      for (let k = 0; k < uv.count; k += 1) uv.setY(k, uv.getY(k) * repeats)
      const body = add(group, shape, this.walls[i % 2]!)
      if (i > 0) {
        const rim = half + 0.17
        add(group, this.style.square ? box(rim * 2, 0.24, rim * 2) : cylinder(rim, rim, 0.24, this.style.sides), this.slab, [0, 0, 0], [0, 0, 0], false)
      }
      this.body.add(group)
      this.storeys.push({ group, body, from, share })
      from += share
    })
  }

  dispose(): void {
    this.group.removeFromParent()
    disposeTree(this.group)
    for (const wall of this.walls) wall.dispose()
    this.slab.dispose()
  }
}
