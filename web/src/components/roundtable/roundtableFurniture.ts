import * as THREE from 'three'
import {
  CERAMIC,
  INK,
  LEATHER,
  LEATHER_GREEN,
  PAPER,
  type StageKit,
} from './stageKit'

/** Height of every desk and table top; seated hands rest just above it */
const DESK_TOP = 0.76

/** A lamp that burns brighter as the day ends */
export interface StageLamp {
  light: THREE.PointLight
  strength: number
}

const CARD = '#c9a56a'

export function buildChair(
  kit: StageKit,
  parent: THREE.Object3D,
  x: number,
  z: number,
  yaw: number,
  cover: string,
): void {
  const g = kit.group(parent, x, 0, z, yaw)
  const seat = kit.paint(cover, 0.55)
  const frame = kit.wood('walnut')
  kit.soft(g, [0.66, 0.14, 0.6], seat, [0, 0.35, 0], [0, 0, 0], 0.05)
  kit.soft(g, [0.66, 0.74, 0.12], seat, [0, 0.8, -0.32], [-0.12, 0, 0], 0.05)
  for (const s of [-1, 1]) {
    kit.soft(g, [0.07, 0.07, 0.48], frame, [s * 0.36, 0.62, -0.06])
    kit.box(g, [0.055, 0.28, 0.055], frame, [s * 0.36, 0.47, 0.13])
    for (const q of [-0.23, 0.23]) kit.box(g, [0.065, 0.3, 0.065], frame, [s * 0.27, 0.15, q])
  }
}

function buildArmchair(
  kit: StageKit,
  parent: THREE.Object3D,
  x: number,
  z: number,
  yaw: number,
): void {
  const g = kit.group(parent, x, 0, z, yaw)
  const hide = kit.paint(LEATHER, 0.55)
  kit.soft(g, [0.96, 0.3, 0.86], hide, [0, 0.24, 0.02], [0, 0, 0], 0.07)
  kit.soft(g, [1.16, 0.78, 0.24], hide, [0, 0.62, -0.38], [-0.14, 0, 0], 0.09)
  for (const s of [-1, 1]) {
    kit.soft(g, [0.2, 0.46, 0.88], hide, [s * 0.58, 0.31, 0], [0, 0, 0], 0.08)
  }
}

/** Woven rug with a border; `round` draws the pattern for a circular one */
function rugTexture(
  kit: StageKit,
  field: string,
  border: string,
  line: string,
  round = false,
): THREE.CanvasTexture {
  return kit.texture(512, 512, (ctx, w) => {
    ctx.fillStyle = border
    ctx.fillRect(0, 0, w, w)
    ctx.strokeStyle = line
    if (round) {
      const c = w / 2
      ctx.fillStyle = field
      ctx.beginPath()
      ctx.arc(c, c, c * 0.84, 0, Math.PI * 2)
      ctx.fill()
      for (const [r, width] of [
        [0.92, 4],
        [0.78, 2],
        [0.3, 3],
      ] as const) {
        ctx.lineWidth = width
        ctx.beginPath()
        ctx.arc(c, c, c * r, 0, Math.PI * 2)
        ctx.stroke()
      }
      ctx.lineWidth = 2
      for (let i = 0; i < 24; i += 1) {
        ctx.save()
        ctx.translate(c, c)
        ctx.rotate((i / 24) * Math.PI * 2)
        ctx.globalAlpha = 0.5
        ctx.strokeRect(c * 0.5, -7, 14, 14)
        ctx.restore()
      }
    } else {
      ctx.fillStyle = field
      ctx.fillRect(37, 37, w - 74, w - 74)
      ctx.lineWidth = 3.5
      ctx.strokeRect(23, 23, w - 46, w - 46)
      ctx.lineWidth = 1.5
      ctx.strokeRect(48, 48, w - 96, w - 96)
      for (let i = 0; i < 121; i += 1) {
        ctx.save()
        ctx.translate(70 + (i % 11) * 37, 70 + Math.floor(i / 11) * 37)
        ctx.rotate(Math.PI / 4)
        ctx.globalAlpha = 0.34
        ctx.strokeRect(-5.5, -5.5, 11, 11)
        ctx.restore()
      }
    }
    ctx.globalAlpha = 0.07
    for (let i = 0; i < 9000; i += 1) {
      ctx.fillStyle = kit.rnd() < 0.5 ? '#000000' : '#ffffff'
      ctx.fillRect(kit.rnd() * w, kit.rnd() * w, 1.5, 1.5)
    }
    ctx.globalAlpha = 1
  })
}

function buildRug(
  kit: StageKit,
  parent: THREE.Object3D,
  at: [number, number],
  size: [number, number],
  colors: [string, string],
  yaw = 0,
): void {
  const mat = kit.printed(rugTexture(kit, colors[0], colors[1], '#c5a565'), 1)
  const rug = kit.box(parent, [size[0], 0.012, size[1]], mat, [at[0], 0.006, at[1]], [0, yaw, 0])
  rug.castShadow = false
}

function paperSheet(
  kit: StageKit,
  parent: THREE.Object3D,
  x: number,
  y: number,
  z: number,
  yaw: number,
  size: [number, number] = [0.28, 0.38],
  color = PAPER,
): void {
  const sheet = kit.box(
    parent,
    [size[0], 0.008, size[1]],
    kit.paint(color, 0.95),
    [x, y + 0.005, z],
    [0, yaw, 0],
  )
  sheet.castShadow = false
}

function bookStack(
  kit: StageKit,
  parent: THREE.Object3D,
  x: number,
  base: number,
  z: number,
  count: number,
  colors: readonly string[],
): void {
  let y = base
  for (let i = 0; i < count; i += 1) {
    const h = 0.035 + kit.rnd() * 0.035
    const color = colors[Math.floor(kit.rnd() * colors.length)]!
    kit.box(
      parent,
      [0.34 + kit.jit(0.03), h, 0.44],
      kit.paint(color, 0.85),
      [x + kit.jit(0.03), y + h / 2, z + kit.jit(0.03)],
      [0, kit.jit(0.22), 0],
    )
    y += h
  }
}

function mug(
  kit: StageKit,
  parent: THREE.Object3D,
  x: number,
  y: number,
  z: number,
  color = CERAMIC,
): void {
  const glaze = kit.paint(color, 0.4)
  kit.cylinder(parent, 0.055, 0.048, 0.12, glaze, [x, y + 0.06, z], [0, 0, 0], 16)
  kit.add(parent, new THREE.TorusGeometry(0.034, 0.011, 6, 12), glaze, [x + 0.064, y + 0.06, z])
  kit.cylinder(parent, 0.047, 0.047, 0.005, kit.paint('#3b2113', 0.4), [x, y + 0.119, z], [0, 0, 0], 16)
}

function noticeBoard(
  kit: StageKit,
  parent: THREE.Object3D,
  at: { x: number; z: number; yaw: number },
  size: [number, number],
  face: THREE.Material,
): void {
  const [w, h] = size
  const b = kit.group(parent, at.x, 0, at.z, at.yaw)
  const pine = kit.wood('pine')
  for (const s of [-1, 1]) kit.box(b, [0.07, 1.95, 0.07], pine, [(s * w) / 2, 0.97, 0])
  kit.soft(b, [w + 0.12, h + 0.12, 0.07], pine, [0, 1.32, 0])
  kit.add(b, new THREE.PlaneGeometry(w, h), face, [0, 1.32, 0.045])
}

function addLamp(
  parent: THREE.Object3D,
  at: [number, number, number],
  strength: number,
  reach: number,
): StageLamp {
  const light = new THREE.PointLight('#ffc27a', 0, reach, 1.8)
  light.position.set(...at)
  parent.add(light)
  return { light, strength }
}

const LAND: ReadonlyArray<{ color: string; shore: ReadonlyArray<[number, number]> }> = [
  {
    color: '#c7a66b',
    shore: [
      [0.08, 0.18], [0.2, 0.12], [0.3, 0.2], [0.26, 0.36], [0.2, 0.44], [0.25, 0.52],
      [0.31, 0.66], [0.27, 0.86], [0.22, 0.72], [0.19, 0.55], [0.12, 0.4],
    ],
  },
  {
    color: '#b98a58',
    shore: [
      [0.45, 0.2], [0.6, 0.12], [0.82, 0.14], [0.93, 0.26], [0.85, 0.42], [0.76, 0.5],
      [0.7, 0.42], [0.62, 0.46], [0.58, 0.7], [0.52, 0.8], [0.48, 0.6], [0.43, 0.5], [0.46, 0.36],
    ],
  },
  { color: '#cdb27c', shore: [[0.8, 0.66], [0.9, 0.64], [0.92, 0.76], [0.82, 0.79]] },
]

function mapTexture(kit: StageKit): THREE.CanvasTexture {
  return kit.texture(1024, 600, (ctx, w, h) => {
    ctx.fillStyle = '#b9c7b8'
    ctx.fillRect(0, 0, w, h)
    ctx.strokeStyle = 'rgba(70, 80, 70, 0.3)'
    ctx.lineWidth = 2
    ctx.beginPath()
    for (let i = 1; i < 12; i += 1) {
      ctx.moveTo((i * w) / 12, 0)
      ctx.lineTo((i * w) / 12, h)
      ctx.moveTo(0, (i * h) / 12)
      ctx.lineTo(w, (i * h) / 12)
    }
    ctx.stroke()
    ctx.strokeStyle = '#6b5232'
    ctx.lineWidth = 4
    ctx.lineJoin = 'round'
    for (const { color, shore } of LAND) {
      ctx.fillStyle = color
      ctx.beginPath()
      shore.forEach(([x, y], i) => (i ? ctx.lineTo(x * w, y * h) : ctx.moveTo(x * w, y * h)))
      ctx.closePath()
      ctx.fill()
      ctx.stroke()
    }
  })
}

function stickyNotesTexture(kit: StageKit): THREE.CanvasTexture {
  const { rnd, jit } = kit
  return kit.texture(1024, 736, (ctx, w, h) => {
    ctx.fillStyle = '#efe9db'
    ctx.fillRect(0, 0, w, h)
    const colors = ['#e8c44f', '#e79a6c', '#9cc08f', '#8fb7c4', '#e6dcb0']
    for (let i = 0; i < 25; i += 1) {
      ctx.save()
      ctx.translate(105 + (i % 6) * 160 + jit(26), 90 + Math.floor(i / 6) * 138 + jit(22))
      ctx.rotate(jit(0.13))
      ctx.fillStyle = 'rgba(0, 0, 0, 0.14)'
      ctx.fillRect(-46, -44, 100, 100)
      ctx.fillStyle = colors[Math.floor(rnd() * colors.length)]!
      ctx.fillRect(-50, -50, 100, 100)
      ctx.strokeStyle = '#4b3a2a'
      ctx.lineWidth = 4
      ctx.beginPath()
      for (let k = 0; k < 3; k += 1) {
        ctx.moveTo(-34, -24 + k * 23)
        ctx.lineTo(-4 + rnd() * 38, -24 + k * 23 + jit(3))
      }
      ctx.stroke()
      ctx.restore()
    }
    ctx.strokeStyle = '#b5452f'
    ctx.lineWidth = 9
    ctx.beginPath()
    ctx.moveTo(80, h - 60)
    ctx.quadraticCurveTo(w * 0.6, h - 110, w - 110, 110)
    ctx.stroke()
  })
}

const CLUES: ReadonlyArray<[number, number]> = [
  [130, 130], [360, 95], [610, 150], [860, 115], [200, 370], [470, 340],
  [760, 380], [150, 590], [400, 580], [650, 600], [890, 580],
]
const THREADS: ReadonlyArray<[number, number]> = [
  [0, 5], [1, 5], [5, 2], [5, 6], [3, 6], [4, 5], [6, 10], [6, 9], [7, 4],
]

function caseBoardTexture(kit: StageKit): THREE.CanvasTexture {
  const { rnd, jit } = kit
  return kit.texture(1024, 704, (ctx, w, h) => {
    ctx.fillStyle = '#b58a57'
    ctx.fillRect(0, 0, w, h)
    ctx.globalAlpha = 0.2
    for (let i = 0; i < 9000; i += 1) {
      ctx.fillStyle = rnd() < 0.5 ? '#7d5530' : '#d3ab76'
      ctx.fillRect(rnd() * w, rnd() * h, 4, 4)
    }
    ctx.globalAlpha = 1
    const pins = CLUES.map(([x, y], i): [number, number] => {
      const a = 62 + rnd() * 26
      const b = 46 + rnd() * 32
      ctx.save()
      ctx.translate(x, y)
      ctx.rotate(jit(0.12))
      ctx.fillStyle = 'rgba(0, 0, 0, 0.22)'
      ctx.fillRect(-a + 6, -b + 7, a * 2, b * 2)
      ctx.fillStyle = i % 3 ? '#f2ead8' : '#d9d2bf'
      ctx.fillRect(-a, -b, a * 2, b * 2)
      if (i % 3 === 0) {
        ctx.fillStyle = '#6b6457'
        ctx.fillRect(-a + 9, -b + 9, a * 2 - 18, b * 2 - 30)
      } else {
        ctx.strokeStyle = '#7b7060'
        ctx.lineWidth = 4
        ctx.beginPath()
        for (let q = 0; q < 4; q += 1) {
          ctx.moveTo(-a + 12, -b + 20 + q * 18)
          ctx.lineTo(a - 14 - rnd() * 40, -b + 20 + q * 18)
        }
        ctx.stroke()
      }
      ctx.restore()
      return [x, y - b + 8]
    })
    ctx.strokeStyle = '#a8231d'
    ctx.lineWidth = 6
    ctx.beginPath()
    for (const [from, to] of THREADS) {
      ctx.moveTo(...pins[from]!)
      ctx.lineTo(...pins[to]!)
    }
    ctx.stroke()
    ctx.fillStyle = '#c8322a'
    for (const [x, y] of pins) {
      ctx.beginPath()
      ctx.arc(x, y, 10, 0, Math.PI * 2)
      ctx.fill()
    }
  })
}

/** Value: a heavy pedestal desk that ran out of room for annual reports */
function valueDesk(kit: StageKit, g: THREE.Group): StageLamp[] {
  const T = DESK_TOP
  const mahogany = kit.wood('mahogany')
  const walnut = kit.wood('walnut')
  kit.soft(g, [2.3, 0.09, 1.12], mahogany, [0, T - 0.045, 0])
  kit.box(g, [1.7, 0.01, 0.76], kit.paint(LEATHER_GREEN, 0.6), [0, T + 0.003, -0.04])
  for (const s of [-1, 1]) {
    kit.soft(g, [0.58, 0.66, 0.96], mahogany, [s * 0.8, 0.36, 0])
    for (let k = 0; k < 3; k += 1) {
      const y = 0.16 + k * 0.2
      kit.soft(g, [0.48, 0.17, 0.03], walnut, [s * 0.8, y, 0.485], [0, 0, 0], 0.012)
      kit.add(g, new THREE.SphereGeometry(0.022, 8, 6), kit.brass, [s * 0.8, y, 0.51])
    }
  }
  kit.box(g, [1.04, 0.48, 0.05], mahogany, [0, 0.47, 0.42])
  bookStack(kit, g, -0.86, T, 0.08, 9, ['#7a2a24', '#2f4536', '#e6dabf', '#34405a', '#b99a5b'])
  bookStack(kit, g, -0.44, T, 0.28, 4, ['#e6dabf', '#8a6a35', '#7a2a24'])
  bookStack(kit, g, 0.92, T, -0.2, 5, ['#e6dabf', '#2f4536', '#6f5138'])
  bookStack(kit, g, -1.58, 0, 0.2, 8, ['#e6dabf', '#7a2a24', '#34405a', '#8a6a35'])
  paperSheet(kit, g, 0.05, T + 0.006, -0.12, 0.1)
  paperSheet(kit, g, 0.16, T + 0.014, -0.07, -0.12)
  mug(kit, g, 0.36, T, 0.06, '#5a6b52')

  kit.cylinder(g, 0.12, 0.14, 0.03, kit.brass, [0.62, T + 0.015, 0.24])
  kit.cylinder(g, 0.014, 0.014, 0.42, kit.brass, [0.62, T + 0.22, 0.24], [0, 0, 0], 8)
  const shade = new THREE.MeshStandardMaterial({
    color: '#2f6b48',
    roughness: 0.25,
    side: THREE.DoubleSide,
    emissive: '#1d4a2f',
    emissiveIntensity: 0.5,
  })
  kit.add(
    g,
    new THREE.CylinderGeometry(0.105, 0.105, 0.46, 20, 1, true, 0, Math.PI),
    shade,
    [0.62, T + 0.41, 0.24],
    [0, 0, Math.PI / 2],
  )
  return [addLamp(g, [0.62, T + 0.32, 0.14], 3.4, 3.2)]
}

/** Quality: a bare oak table with a magnifier; only what earns its place stays */
function qualityDesk(kit: StageKit, g: THREE.Group): StageLamp[] {
  const T = DESK_TOP
  const oak = kit.wood('oak')
  kit.soft(g, [2.05, 0.055, 0.95], oak, [0, T - 0.028, 0])
  for (const s of [-1, 1]) {
    for (const q of [-1, 1]) {
      kit.cylinder(g, 0.035, 0.022, 0.73, oak, [s * 0.92, 0.365, q * 0.38], [q * 0.07, 0, s * -0.07], 10)
    }
  }
  kit.soft(g, [0.32, 0.03, 0.42], kit.paint('#2c2e33', 0.7), [0.06, T + 0.016, -0.06], [0, 0, 0], 0.01)
  paperSheet(kit, g, -0.4, T, -0.05, 0)
  const lens = kit.group(g, -0.36, T + 0.03, 0.02, 0.6)
  kit.add(lens, new THREE.TorusGeometry(0.085, 0.013, 8, 24), kit.brass, [0, 0, 0], [Math.PI / 2, 0, 0])
  kit.cylinder(lens, 0.015, 0.018, 0.19, kit.wood('walnut'), [0.18, 0, 0], [0, 0, Math.PI / 2], 8)
  kit.cylinder(g, 0.05, 0.075, 0.24, kit.paint(CERAMIC, 0.4), [0.76, T + 0.12, 0.2])
  for (let k = 0; k < 5; k += 1) {
    const a = kit.jit(0.45)
    const b = kit.jit(0.3)
    kit.cylinder(
      g,
      0.006,
      0.008,
      0.5,
      kit.wood('pine'),
      [0.76 - a * 0.2, T + 0.44, 0.2 + b * 0.2],
      [b, 0, a],
      5,
    )
    kit.add(g, new THREE.SphereGeometry(0.034, 8, 6), kit.paint('#f0e2d6', 0.9), [
      0.76 - a * 0.46,
      T + 0.68,
      0.2 + b * 0.46,
    ])
  }
  return []
}

/** Growth: plywood on trestles, too many mugs, a balsa rocket and a wall of sticky notes */
function growthDesk(kit: StageKit, g: THREE.Group): StageLamp[] {
  const T = DESK_TOP
  const pine = kit.wood('pine')
  kit.soft(g, [2.25, 0.07, 1.0], kit.wood('ply'), [0, T - 0.035, 0], [0, 0.015, 0])
  for (const s of [-1, 1]) {
    for (const q of [-1, 1]) {
      for (const e of [-1, 1]) {
        kit.box(g, [0.06, 0.76, 0.06], pine, [s * 0.85 + e * 0.12, 0.36, q * 0.33], [0, 0, e * 0.3])
      }
    }
  }
  const laptop = kit.group(g, 0.05, T, 0.04, 0.12)
  const shell = kit.paint('#8d8980', 0.45)
  kit.soft(laptop, [0.5, 0.025, 0.34], shell, [0, 0.015, 0], [0, 0, 0], 0.01)
  kit.soft(laptop, [0.5, 0.33, 0.02], shell, [0, 0.17, 0.21], [0.25, 0, 0], 0.01)
  mug(kit, g, 0.52, T, -0.06, '#b5452f')
  mug(kit, g, 0.68, T, 0.12)
  mug(kit, g, -0.42, T, 0.26, '#3f6b77')
  for (const [x, z] of [
    [-0.62, -0.2],
    [0.42, 0.34],
    [-0.25, 0.38],
  ] as const) {
    kit.add(
      g,
      new THREE.IcosahedronGeometry(0.055, 0),
      kit.paint(PAPER, 0.95),
      [x, T + 0.045, z],
      [kit.rnd(), kit.rnd(), 0],
    )
  }
  paperSheet(kit, g, -0.72, T, 0.05, 0.4)
  paperSheet(kit, g, -0.6, T + 0.009, 0.12, -0.25)

  const rocket = kit.group(g, 0.94, T, 0.2, 0.4)
  rocket.rotation.z = -0.07
  const red = kit.paint('#b5452f', 0.6)
  kit.cylinder(rocket, 0.075, 0.09, 0.4, kit.paint(PAPER, 0.95), [0, 0.32, 0])
  kit.add(rocket, new THREE.ConeGeometry(0.076, 0.2, 20), red, [0, 0.62, 0])
  kit.cylinder(rocket, 0.092, 0.092, 0.035, red, [0, 0.16, 0])
  for (let k = 0; k < 3; k += 1) {
    const fin = kit.group(rocket, 0, 0, 0, (k * 2 * Math.PI) / 3)
    kit.box(fin, [0.02, 0.22, 0.13], red, [0, 0.12, 0.12], [-0.3, 0, 0])
  }
  noticeBoard(
    kit,
    g,
    { x: -1.8, z: -1.3, yaw: 0.3 },
    [1.6, 1.15],
    kit.printed(stickyNotesTexture(kit)),
  )
  return []
}

/** Macro: a map table with a turning globe */
function macroDesk(kit: StageKit, g: THREE.Group, turning: THREE.Object3D[]): StageLamp[] {
  const T = DESK_TOP
  const walnut = kit.wood('walnut')
  const world = mapTexture(kit)
  kit.soft(g, [2.35, 0.08, 1.12], walnut, [0, T - 0.04, 0])
  for (const s of [-1, 1]) kit.soft(g, [0.1, 0.68, 0.92], walnut, [s * 1.03, 0.34, 0])
  kit.box(g, [1.96, 0.08, 0.07], walnut, [0, 0.24, 0.2])
  const chart = kit.add(
    g,
    new THREE.PlaneGeometry(1.3, 0.76),
    kit.printed(world),
    [-0.18, T + 0.004, 0.08],
    [-Math.PI / 2, 0, 0.05],
  )
  chart.castShadow = false
  kit.box(g, [0.62, 0.012, 0.045], kit.brass, [-0.35, T + 0.012, 0.18], [0, 0.5, 0])
  kit.cylinder(g, 0.06, 0.06, 0.03, kit.brass, [0.3, T + 0.02, 0.28])
  mug(kit, g, -0.94, T, -0.2, '#7d3a2b')

  const stand = kit.group(g, 0.86, T, 0.14)
  kit.cylinder(stand, 0.1, 0.13, 0.04, walnut, [0, 0.02, 0])
  kit.cylinder(stand, 0.015, 0.02, 0.14, kit.brass, [0, 0.1, 0], [0, 0, 0], 8)
  kit.add(
    stand,
    new THREE.TorusGeometry(0.232, 0.011, 8, 32, Math.PI * 1.1),
    kit.brass,
    [0, 0.36, 0],
    [0, 0, -1.9],
  )
  const globe = kit.add(
    stand,
    new THREE.SphereGeometry(0.2, 24, 16),
    kit.printed(world, 0.6),
    [0, 0.36, 0],
    [0.1, 2.2, 0.4],
  )
  turning.push(globe)
  // Beside the desk rather than behind it, clear of the way to the lounge
  noticeBoard(kit, g, { x: 2.05, z: -0.6, yaw: -0.25 }, [1.7, 1.0], kit.printed(world))
  for (let k = 0; k < 3; k += 1) {
    kit.cylinder(
      g,
      0.045,
      0.045,
      0.9,
      kit.paint(PAPER, 0.95),
      [-1.5 - k * 0.1, 0.46, -0.25 + kit.jit(0.08)],
      [kit.jit(0.1), 0, kit.jit(0.14)],
      12,
    )
  }
  return []
}

/** Skeptic: a steel desk, case files and a board of red thread */
function skepticDesk(kit: StageKit, g: THREE.Group): StageLamp[] {
  const T = DESK_TOP
  const steel = kit.paint('#5f665c', 0.55)
  const drawer = kit.paint('#6c7468', 0.5)
  const ink = kit.paint(INK, 0.6)
  kit.soft(g, [2.15, 0.07, 1.05], steel, [0, T - 0.035, 0])
  kit.soft(g, [0.55, 0.66, 0.95], steel, [0.76, 0.34, 0])
  for (const y of [0.19, 0.5]) {
    kit.soft(g, [0.47, 0.26, 0.02], drawer, [0.76, y, 0.48], [0, 0, 0], 0.01)
    kit.box(g, [0.14, 0.025, 0.03], kit.brass, [0.76, y + 0.04, 0.5])
  }
  for (const q of [-0.45, 0.45]) kit.box(g, [0.06, 0.72, 0.06], steel, [-1.01, 0.36, q])
  const folders = [CARD, '#bd9759', '#d3b27c']
  bookStack(kit, g, -0.75, T, 0.14, 7, folders)
  bookStack(kit, g, 0.86, T, -0.12, 4, folders)
  paperSheet(kit, g, 0.08, T, -0.06, 0.22, [0.36, 0.44], CARD)
  paperSheet(kit, g, 0.1, T + 0.008, -0.05, 0.16)
  paperSheet(kit, g, 0.12, T + 0.014, 0.04, 0.5, [0.19, 0.05], '#a8322a')
  mug(kit, g, -0.34, T, 0.3, INK)

  const lamp = kit.group(g, 0.52, T, 0.29, -0.7)
  kit.cylinder(lamp, 0.11, 0.12, 0.03, ink, [0, 0.015, 0])
  kit.box(lamp, [0.025, 0.36, 0.025], ink, [0, 0.19, 0], [0, 0, 0.25])
  kit.box(lamp, [0.025, 0.3, 0.025], ink, [0.05, 0.47, 0], [0, 0, -0.85])
  const shade = new THREE.MeshStandardMaterial({
    color: '#8c2f27',
    roughness: 0.5,
    side: THREE.DoubleSide,
  })
  kit.add(lamp, new THREE.ConeGeometry(0.11, 0.17, 20, 1, true), shade, [0.19, 0.53, 0], [0, 0, 0.5])
  noticeBoard(
    kit,
    g,
    { x: 1.75, z: -1.35, yaw: -0.3 },
    [1.75, 1.2],
    kit.printed(caseBoardTexture(kit), 1),
  )
  return [addLamp(lamp, [0.24, 0.4, 0], 3.4, 3.2)]
}

const DESKS: Record<
  string,
  {
    cover: string
    build: (kit: StageKit, g: THREE.Group, turning: THREE.Object3D[]) => StageLamp[]
  }
> = {
  value_guru: { cover: LEATHER, build: valueDesk },
  quality_guru: { cover: '#4a4d50', build: qualityDesk },
  growth_guru: { cover: '#c8c0b0', build: growthDesk },
  macro_tactical_guru: { cover: LEATHER, build: macroDesk },
  skeptic_guru: { cover: '#3b3a36', build: skepticDesk },
}

/** Builds the desk that belongs to one guru; things in `turning` rotate slowly */
export function buildGuruDesk(
  kit: StageKit,
  parent: THREE.Object3D,
  speakerId: string,
  turning: THREE.Object3D[],
): StageLamp[] {
  const desk = DESKS[speakerId]
  if (!desk) return []
  const g = kit.group(parent)
  buildChair(kit, g, kit.jit(0.02), -0.94, kit.jit(0.07), desk.cover)
  return desk.build(kit, g, turning)
}

export function buildBookcase(
  kit: StageKit,
  parent: THREE.Object3D,
  x: number,
  z: number,
  width: number,
): void {
  const g = kit.group(parent, x, 0, z)
  const walnut = kit.wood('walnut')
  const spines = [
    '#6b2f25', '#2f4536', '#3b3a4f', '#8a6a35', '#7d4a2c', '#57606a', '#a39272', '#442a22',
  ].map((c) => kit.paint(c, 0.8))
  kit.box(g, [width, 3.7, 0.08], walnut, [0, 1.85, -0.22])
  for (const s of [-1, 1]) kit.soft(g, [0.1, 3.8, 0.52], walnut, [(s * width) / 2, 1.9, 0])
  for (let row = 0; row < 6; row += 1) {
    const y = 0.12 + row * 0.7
    kit.box(g, [width, 0.07, 0.5], walnut, [0, y, 0])
    if (row === 5) break
    let bx = -width / 2 + 0.12
    while (bx < width / 2 - 0.2) {
      if (kit.rnd() < 0.1) {
        bx += 0.2 + kit.rnd() * 0.35
        continue
      }
      const w = 0.055 + kit.rnd() * 0.075
      const h = 0.36 + kit.rnd() * 0.2
      const lean = kit.rnd() < 0.08 ? 0.16 : 0
      const spine = spines[Math.floor(kit.rnd() * spines.length)]!
      const book = kit.box(
        g,
        [w, h, 0.3],
        spine,
        [bx + w / 2, y + 0.04 + h / 2, 0.02 + kit.jit(0.03)],
        [0, 0, lean],
      )
      book.castShadow = false
      bx += w + 0.006 + (lean ? 0.07 : 0)
    }
  }
}

export function buildPlant(
  kit: StageKit,
  parent: THREE.Object3D,
  x: number,
  z: number,
  scale: number,
): void {
  const g = kit.group(parent, x, 0, z, kit.rnd() * 6)
  g.scale.setScalar(scale)
  kit.cylinder(g, 0.3, 0.21, 0.46, kit.paint('#a65f3e', 0.9), [0, 0.23, 0])
  kit.cylinder(g, 0.27, 0.27, 0.02, kit.paint('#3b2a1d', 1), [0, 0.45, 0])
  for (let i = 0; i < 15; i += 1) {
    const length = 0.6 + kit.rnd() * 0.45
    const stem = kit.group(kit.group(g, 0, 0.44, 0, i * 2.4))
    stem.rotation.x = 0.35 + (i % 5) * 0.17
    const leaf = kit.add(
      stem,
      new THREE.SphereGeometry(0.5, 8, 6),
      kit.paint(['#4d6b3c', '#5c7a45', '#3f5c36'][i % 3]!, 0.8),
      [0, length * 0.72, 0],
      [0.1, 0, 0],
    )
    leaf.scale.set(0.22, length, 0.05)
  }
}

/** Round council table with an open well in the middle for the price chart */
export function buildCouncilTable(
  kit: StageKit,
  parent: THREE.Object3D,
  center: { x: number; z: number },
  seatAngles: readonly number[],
): void {
  const T = DESK_TOP
  const outer = 2.08
  const inner = 1.16
  const t = kit.group(parent, center.x, 0, center.z)
  const mahogany = kit.wood('mahogany')
  const flat: [number, number, number] = [-Math.PI / 2, 0, 0]
  const top = (from: number, to: number, y: number, mat: THREE.Material) =>
    kit.add(t, new THREE.RingGeometry(from, to, 64), mat, [0, y, 0], flat)

  // Closed cross-section swept around: rounded outer edge, underside, wall of the well
  const edge = [
    [outer - 0.03, T],
    [outer, T - 0.03],
    [outer, T - 0.08],
    [outer - 0.04, T - 0.11],
    [1.5, T - 0.13],
    [1.36, 0.2],
    [1.44, 0.12],
    [1.44, 0],
  ].map(([r, y]) => new THREE.Vector2(r, y))
  kit.add(t, new THREE.LatheGeometry(edge.reverse(), 64), mahogany, [0, 0, 0])
  const well = [
    [inner, T],
    [inner, 0.56],
  ].map(([r, y]) => new THREE.Vector2(r, y))
  kit.add(t, new THREE.LatheGeometry(well, 48), kit.paint('#2b1a12', 0.7), [0, 0, 0])
  top(inner, outer - 0.03, T, mahogany)
  top(1.3, 1.74, T + 0.004, kit.paint(LEATHER_GREEN, 0.7))
  kit.add(t, new THREE.TorusGeometry(inner, 0.026, 8, 56), kit.brass, [0, T, 0], [Math.PI / 2, 0, 0])
  kit.add(
    t,
    new THREE.TorusGeometry(outer - 0.01, 0.014, 6, 64),
    kit.brass,
    [0, T - 0.055, 0],
    [Math.PI / 2, 0, 0],
  )
  kit.cylinder(t, inner, inner, 0.02, kit.paint('#24312a', 0.8), [0, 0.57, 0], [0, 0, 0], 48)
  kit.cylinder(t, 0.5, 0.56, 0.06, kit.brass, [0, 0.61, 0], [0, 0, 0], 40)

  seatAngles.forEach((angle, i) => {
    const at = (offset: number, r: number): [number, number] => [
      Math.cos(angle + offset) * r,
      Math.sin(angle + offset) * r,
    ]
    const [px, pz] = at(0.04, 1.6)
    paperSheet(kit, t, px, T + 0.006, pz, -angle + Math.PI / 2 + kit.jit(0.3), [0.3, 0.4])
    if (i % 2) {
      const [mx, mz] = at(0.24, 1.7)
      mug(kit, t, mx, T + 0.004, mz)
    } else {
      const [bx, bz] = at(-0.24, 1.55)
      const colors = i ? ['#34405a', '#e6dabf'] : ['#7a2a24', '#e6dabf']
      bookStack(kit, t, bx, T + 0.004, bz, 2, colors)
    }
  })
}

/** Hermes' platform and closed lectern, wide enough to hide the knees when taking notes */
export function buildLectern(kit: StageKit, parent: THREE.Object3D): void {
  const mahogany = kit.wood('mahogany')
  const walnut = kit.wood('walnut')
  const base = 0.14
  kit.soft(parent, [3.6, base, 2.7], walnut, [0, base / 2, -6.5], [0, 0, 0], 0.03)
  const mat = kit.box(parent, [3.1, 0.008, 1.5], kit.paint('#6a2f25', 1), [0, base + 0.004, -6.75])
  mat.castShadow = false
  const g = kit.group(parent, 0, base, -5.44)
  kit.soft(g, [1.36, 0.1, 0.5], mahogany, [0, 0.05, 0])
  kit.soft(g, [1.2, 0.86, 0.4], mahogany, [0, 0.52, 0])
  kit.soft(g, [1.36, 0.06, 0.56], mahogany, [0, 0.98, 0], [0.16, 0, 0])
  for (const s of [-1, 1]) {
    kit.soft(g, [0.46, 0.58, 0.03], walnut, [s * 0.29, 0.52, 0.205], [0, 0, 0], 0.012)
  }
  kit.cylinder(g, 0.13, 0.13, 0.03, kit.brass, [0, 0.55, 0.225], [Math.PI / 2, 0, 0], 28)
  const sheet = kit.box(
    g,
    [0.3, 0.008, 0.4],
    kit.paint(PAPER, 0.95),
    [0.03, 1.02, 0],
    [0.16, 0.06, 0],
  )
  sheet.castShadow = false
}

/** Portfolio owner's desk, kept clear of the walking aisle on its right */
export function buildOwnerCorner(
  kit: StageKit,
  parent: THREE.Object3D,
  center: { x: number; z: number },
  seat: { x: number; z: number },
): void {
  const T = DESK_TOP
  const walnut = kit.wood('walnut')
  buildRug(kit, parent, [center.x, center.z], [5.4, 4.1], ['#34405a', '#2c2018'])
  const g = kit.group(parent, center.x, 0, center.z + 0.35)
  kit.soft(g, [2.1, 0.08, 0.95], walnut, [0, T - 0.04, 0])
  for (const s of [-1, 1]) kit.soft(g, [0.46, 0.68, 0.82], walnut, [s * 0.78, 0.35, 0])
  kit.box(g, [1.2, 0.48, 0.05], walnut, [0, 0.48, 0.34])
  paperSheet(kit, g, -0.08, T, -0.12, 0.1)
  bookStack(kit, g, 0.74, T, 0.04, 3, ['#e6dabf', '#34405a', '#7a2a24'])
  mug(kit, g, -0.5, T, -0.02)
  buildChair(kit, parent, seat.x, seat.z, 0.28, LEATHER)
}

/** Reading corner with one seat for every guru who sits this meeting out */
export function buildLounge(
  kit: StageKit,
  parent: THREE.Object3D,
  seats: ReadonlyArray<{ x: number; z: number; rotY: number }>,
): StageLamp[] {
  const walnut = kit.wood('walnut')
  buildRug(kit, parent, [9.5, -4.8], [4.3, 4.2], ['#7a3b2a', '#33261d'], -0.04)
  const [first, ...others] = seats
  if (first) {
    kit.cylinder(parent, 0.42, 0.42, 0.3, kit.paint(LEATHER_GREEN, 0.6), [first.x, 0.27, first.z], [0, 0, 0], 28)
    kit.cylinder(parent, 0.36, 0.34, 0.12, walnut, [first.x, 0.06, first.z], [0, 0, 0], 28)
  }
  for (const s of others) buildArmchair(kit, parent, s.x, s.z, s.rotY)

  const side = kit.group(parent, 11.35, 0, -4.75)
  kit.cylinder(side, 0.38, 0.38, 0.05, walnut, [0, 0.52, 0], [0, 0, 0], 28)
  kit.cylinder(side, 0.04, 0.05, 0.48, kit.brass, [0, 0.26, 0], [0, 0, 0], 12)
  bookStack(kit, side, -0.06, 0.545, 0, 2, ['#7a2a24', '#e6dabf'])
  mug(kit, side, 0.24, 0.545, 0.12)

  const lamp = kit.group(parent, 11.5, 0, -6.2)
  kit.cylinder(lamp, 0.16, 0.18, 0.04, kit.brass, [0, 0.02, 0])
  kit.cylinder(lamp, 0.018, 0.018, 1.75, kit.brass, [0, 0.9, 0], [0, 0, 0], 8)
  const shade = new THREE.MeshStandardMaterial({
    color: '#ecd6a8',
    emissive: '#e0a75a',
    emissiveIntensity: 0.6,
    side: THREE.DoubleSide,
  })
  kit.add(lamp, new THREE.CylinderGeometry(0.2, 0.33, 0.36, 24, 1, true), shade, [0, 1.85, 0])
  return [addLamp(lamp, [-0.1, 1.7, 0.1], 11, 7)]
}

interface CalculatorHandle {
  bulbs: THREE.Mesh[]
  gears: THREE.Object3D[]
}

/** The sandbox calculator: a cabinet of dials and brass gears that wakes up while it works */
export function buildCalculatorCabinet(
  kit: StageKit,
  parent: THREE.Object3D,
  at: { x: number; z: number },
): CalculatorHandle {
  const walnut = kit.wood('walnut')
  // Local +Z is the working side, turned to face whoever stands on the left
  const g = kit.group(parent, at.x, 0, at.z, -Math.PI / 2)
  kit.soft(g, [1.3, 2.05, 0.95], walnut, [0, 1.1, 0], [0, 0, 0], 0.03)
  kit.soft(g, [1.42, 0.1, 1.07], walnut, [0, 0.05, 0])
  kit.soft(g, [1.42, 0.08, 1.07], walnut, [0, 2.15, 0])
  for (const y of [0.3, 0.58]) {
    kit.soft(g, [1.1, 0.24, 0.03], kit.wood('mahogany'), [0, y, 0.48], [0, 0, 0], 0.012)
    for (const s of [-1, 1]) {
      kit.add(g, new THREE.SphereGeometry(0.025, 8, 6), kit.brass, [s * 0.25, y, 0.51])
    }
  }
  kit.box(g, [1.12, 0.05, 0.3], walnut, [0, 0.8, 0.6])
  kit.box(g, [0.24, 0.008, 0.36], kit.paint(PAPER, 0.95), [-0.26, 0.83, 0.62])
  kit.box(g, [1.1, 1.16, 0.02], kit.paint('#2b221b', 0.7), [0, 1.44, 0.47])

  const face = kit.paint(PAPER, 0.9)
  for (let i = 0; i < 6; i += 1) {
    const x = -0.36 + (i % 3) * 0.36
    const y = 1.16 + Math.floor(i / 3) * 0.32
    const up: [number, number, number] = [Math.PI / 2, 0, 0]
    kit.cylinder(g, 0.13, 0.13, 0.03, kit.brass, [x, y, 0.49], up, 20)
    kit.cylinder(g, 0.108, 0.108, 0.034, face, [x, y, 0.492], up, 20)
    kit.box(g, [0.014, 0.09, 0.01], kit.paint(INK, 0.6), [x, y, 0.514], [0, 0, kit.jit(1.4)])
  }

  const gears = [-0.24, 0.2].map((x, i) => {
    const gear = kit.group(g, x, 1.83, 0.5)
    const r = i ? 0.13 : 0.17
    kit.cylinder(gear, r * 0.8, r * 0.8, 0.04, kit.brass, [0, 0, 0], [Math.PI / 2, 0, 0], 20)
    for (let k = 0; k < 10; k += 1) {
      const a = (k / 10) * Math.PI * 2
      kit.box(
        gear,
        [r * 0.3, 0.045, 0.04],
        kit.brass,
        [Math.cos(a) * r * 0.86, Math.sin(a) * r * 0.86, 0],
        [0, 0, a],
      )
    }
    return gear
  })

  const bulbs = Array.from({ length: 5 }, (_, i) => {
    const glass = new THREE.MeshStandardMaterial({
      color: '#d9a14e',
      emissive: '#ffb14d',
      emissiveIntensity: 0.15,
      roughness: 0.3,
    })
    const bulb = kit.add(g, new THREE.SphereGeometry(0.04, 12, 8), glass, [-0.4 + i * 0.2, 1.01, 0.49])
    bulb.castShadow = false
    return bulb
  })
  return { bulbs, gears }
}

/** Rug between the desks and the table where two gurus face each other */
export function buildDuelRug(
  kit: StageKit,
  parent: THREE.Object3D,
  at: { x: number; z: number },
): void {
  const mat = kit.printed(rugTexture(kit, '#7a3b2a', '#33261d', '#d3b170', true), 1)
  const rug = kit.add(
    parent,
    new THREE.CircleGeometry(1.5, 48),
    mat,
    [at.x, 0.018, at.z],
    [-Math.PI / 2, 0, 0],
  )
  rug.castShadow = false
}

export function buildCouncilRug(
  kit: StageKit,
  parent: THREE.Object3D,
  center: { x: number; z: number },
): void {
  buildRug(kit, parent, [center.x, center.z], [8.6, 6.1], ['#2f4a3c', '#6a2f25'], 0.02)
}
