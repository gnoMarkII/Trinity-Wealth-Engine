import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'

export type RobloxFaceMood = 'normal' | 'speaking' | 'thinking' | 'blink'

/** Shoulder swing, elbow bend and outward tilt */
type ArmRest = readonly [shoulder: number, elbow: number, tilt: number]

/** Everything that makes one guru look like nobody else */
export interface AvatarLook {
  skin: string
  brow: string
  browWidth?: number
  /** Lowers the mouth to leave room for a moustache, in face-canvas pixels */
  mouthDrop?: number
  /** Raises the right eyebrow, in face-canvas pixels */
  raise?: number
  smile: 'smile' | 'flat' | 'grin' | 'smirk'
  beard?: string
  coat: string
  sleeve?: string
  shirt: string
  /** Depth of the shirt opening, in chest-canvas pixels */
  opening?: number
  tie?: string
  lapel?: string
  button: string
  doubleBreasted?: boolean
  hoodie?: boolean
  bareForearms?: boolean
  pants: string
  shoe?: string
  /** Shoulder width and torso height compared with the standard body */
  size: readonly [number, number]
  /** Habitual head position: nod, turn, tilt */
  head?: readonly [number, number, number]
  /** Habit of each arm while waiting at the desk */
  deskLeft?: ArmRest
  deskRight?: ArmRest
  dress: (parts: DressParts) => void
}

interface DressParts {
  head: THREE.Object3D
  /** Origin at the hips */
  torso: THREE.Object3D
  leftArm: THREE.Object3D
  rightArm: THREE.Object3D
  torsoHeight: number
}

const SPECTACLE_GOLD = '#b08a45'

export function paint(color: string): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({ color, roughness: 0.8 })
}

export function part(
  parent: THREE.Object3D,
  geom: THREE.BufferGeometry,
  mat: THREE.Material,
  at: readonly [number, number, number],
  turn: readonly [number, number, number] = [0, 0, 0],
): THREE.Mesh {
  const mesh = new THREE.Mesh(geom, mat)
  mesh.position.set(...at)
  mesh.rotation.set(...turn)
  mesh.castShadow = true
  parent.add(mesh)
  return mesh
}

export function softBox(w: number, h: number, d: number, radius: number): THREE.BufferGeometry {
  return new RoundedBoxGeometry(w, h, d, 1, Math.min(radius, w / 2.1, h / 2.1, d / 2.1))
}

/** Hair that hugs the skull: crown plus the back of the head */
function hairCap(head: THREE.Object3D, mat: THREE.Material, height = 0.7): void {
  const crown = part(
    head,
    new THREE.SphereGeometry(0.284, 24, 8, 0, Math.PI * 2, 0, 1.6),
    mat,
    [0, 0.39, -0.03],
    [-0.24, 0, 0],
  )
  crown.scale.y = height
  part(
    head,
    new THREE.CylinderGeometry(0.281, 0.27, 0.24, 20, 1, true, Math.PI * 0.6, Math.PI * 0.8),
    mat,
    [0, 0.29, -0.015],
  )
}

function glasses(head: THREE.Object3D, mat: THREE.Material, radius: number): void {
  for (const s of [-1, 1]) {
    part(
      head,
      new THREE.TorusGeometry(radius, 0.0115, 6, 20),
      mat,
      [s * 0.094, 0.31, 0.262],
      [0, s * 0.34, 0],
    )
    part(head, new THREE.BoxGeometry(0.012, 0.016, 0.24), mat, [s * 0.25, 0.32, 0.12])
  }
  part(head, new THREE.BoxGeometry(0.05, 0.014, 0.014), mat, [0, 0.32, 0.287])
}

const CURLS: ReadonlyArray<[number, number, number]> = [
  [-0.17, 0.08, 0.5],
  [-0.05, 0.15, 0.25],
  [0.08, 0.14, -0.3],
  [0.18, 0.04, -0.6],
  [0.02, -0.02, 0.1],
  [-0.12, -0.12, 0.4],
  [0.13, -0.13, -0.3],
]

const LOOKS: Record<string, AvatarLook> = {
  value_guru: {
    skin: '#e8b98f',
    brow: '#d8d2c6',
    browWidth: 14,
    smile: 'smile',
    coat: '#6f5138',
    shirt: '#efe6d2',
    tie: '#7a2a24',
    button: '#d8b36a',
    pants: '#4b443c',
    size: [1.12, 0.97],
    head: [0.1, 0, 0],
    dress: ({ head, leftArm, rightArm }) => {
      const silver = paint('#dcd6ca')
      part(
        head,
        new THREE.CylinderGeometry(0.284, 0.272, 0.2, 24, 1, false, Math.PI * 0.42, Math.PI * 1.16),
        silver,
        [0, 0.35, -0.012],
      )
      for (const s of [-1, 1]) {
        part(head, new THREE.SphereGeometry(0.085, 12, 8), silver, [s * 0.25, 0.37, -0.03])
      }
      glasses(head, paint(SPECTACLE_GOLD), 0.072)
      // Leather elbow patches on a cardigan he has owned for decades
      for (const arm of [leftArm, rightArm]) {
        part(arm, softBox(0.23, 0.13, 0.12, 0.04), paint('#3f2a1b'), [0, -0.25, -0.07])
      }
    },
  },
  quality_guru: {
    skin: '#c98f66',
    brow: '#1f1815',
    smile: 'flat',
    coat: '#3a3d42',
    sleeve: '#f0ebe0',
    shirt: '#f0ebe0',
    tie: '#3a4a63',
    button: '#b08a45',
    bareForearms: true,
    pants: '#2c2e33',
    size: [0.95, 1.05],
    head: [0.07, 0, 0],
    dress: ({ head }) => {
      const hair = paint('#231b18')
      hairCap(head, hair)
      part(head, softBox(0.36, 0.07, 0.12, 0.03), hair, [0.05, 0.485, 0.18], [0.25, 0, -0.1])
      part(head, new THREE.SphereGeometry(0.115, 14, 10), hair, [0, 0.53, -0.2])
      glasses(head, paint('#26221f'), 0.066)
    },
  },
  growth_guru: {
    skin: '#f0c49b',
    brow: '#9a5f28',
    raise: 8,
    smile: 'grin',
    coat: '#c98a2c',
    shirt: '#efe9dc',
    button: '#2b1d12',
    hoodie: true,
    pants: '#4a5a6b',
    shoe: '#e9e3d6',
    size: [1, 1],
    head: [0, 0, 0.06],
    deskLeft: [-1.15, -1.55, -0.3],
    dress: ({ head, torso, torsoHeight }) => {
      const hair = paint('#a9682c')
      hairCap(head, hair, 0.68)
      CURLS.forEach(([x, z, t], i) => {
        part(head, softBox(0.14, 0.16, 0.13, 0.05), hair, [x, 0.55 + (i % 3) * 0.012, z], [0.3, t, t])
      })
      part(
        torso,
        new THREE.TorusGeometry(0.2, 0.065, 8, 20),
        paint('#b87c25'),
        [0, torsoHeight, -0.05],
        [1.35, 0, 0],
      )
    },
  },
  macro_tactical_guru: {
    skin: '#8f5d3e',
    brow: '#1c1310',
    smile: 'smile',
    beard: '#2a1c16',
    coat: '#33465a',
    shirt: '#33465a',
    opening: 90,
    button: '#c9a45c',
    doubleBreasted: true,
    pants: '#5b4a3a',
    size: [1.08, 1.03],
    dress: ({ head, torso, torsoHeight }) => {
      const felt = paint('#7d3a2b')
      const beret = part(
        head,
        new THREE.SphereGeometry(0.3, 24, 9, 0, Math.PI * 2, 0, 1.6),
        felt,
        [0.02, 0.42, -0.015],
        [0, 0, -0.08],
      )
      beret.scale.y = 0.68
      part(
        head,
        new THREE.TorusGeometry(0.272, 0.043, 8, 28),
        paint('#6b3024'),
        [0, 0.43, -0.012],
        [Math.PI / 2, 0, 0],
      )
      const scarf = paint('#d8c08a')
      part(
        torso,
        new THREE.TorusGeometry(0.19, 0.075, 8, 20),
        scarf,
        [0, torsoHeight + 0.01, 0],
        [Math.PI / 2, 0, 0],
      )
      part(torso, softBox(0.15, 0.42, 0.06, 0.03), scarf, [0.12, torsoHeight - 0.22, 0.2], [0, 0, 0.08])
    },
  },
  skeptic_guru: {
    skin: '#dcaa82',
    brow: '#3b2718',
    raise: 14,
    smile: 'smirk',
    mouthDrop: 30,
    coat: '#a5835a',
    shirt: '#e7ddc8',
    tie: '#2b2622',
    lapel: '#8e6e48',
    button: '#4a3220',
    pants: '#3a332d',
    size: [1.04, 1.04],
    head: [0.05, 0, 0],
    deskLeft: [-1.0, -2.0, 0.42],
    dress: ({ head, torso, torsoHeight }) => {
      const felt = paint('#5a3f2a')
      const hat = new THREE.Group()
      hat.position.set(0, 0.43, -0.01)
      hat.rotation.set(0.1, 0, -0.09)
      head.add(hat)
      part(hat, new THREE.CylinderGeometry(0.4, 0.42, 0.03, 28), felt, [0, 0, 0])
      part(hat, new THREE.CylinderGeometry(0.2, 0.275, 0.25, 28), felt, [0, 0.13, 0])
      part(hat, new THREE.CylinderGeometry(0.27, 0.28, 0.06, 28), paint('#2b1d14'), [0, 0.045, 0])
      part(head, softBox(0.19, 0.036, 0.05, 0.015), paint('#3b2718'), [0, 0.238, 0.266])
      const collar = paint('#8e6e48')
      for (const s of [-1, 1]) {
        part(
          torso,
          softBox(0.17, 0.2, 0.3, 0.04),
          collar,
          [s * 0.2, torsoHeight + 0.03, -0.02],
          [0, 0, s * -0.35],
        )
      }
      // Long trench coat reaching over the thighs
      part(torso, softBox(0.65, 0.34, 0.42, 0.06), paint('#a5835a'), [0, 0.03, 0])
    },
  },
  hermes_moderator: {
    skin: '#e9bd94',
    brow: '#4a3221',
    smile: 'smile',
    coat: '#2c3a52',
    shirt: '#f3ede1',
    tie: '#b08a45',
    lapel: '#243046',
    button: '#c9a45c',
    doubleBreasted: true,
    pants: '#7c7466',
    size: [1, 1.03],
    dress: ({ head, torso, torsoHeight }) => {
      const hair = paint('#4a3221')
      hairCap(head, hair, 0.74)
      part(head, softBox(0.42, 0.1, 0.14, 0.045), hair, [-0.03, 0.5, 0.17], [0.3, 0, 0.16])
      // Small gold feather on the lapel
      const gold = paint('#c9a45c')
      for (let i = 0; i < 3; i += 1) {
        part(
          torso,
          new THREE.BoxGeometry(0.1 - i * 0.022, 0.02, 0.02),
          gold,
          [-0.17, torsoHeight - 0.2 - i * 0.026, 0.175],
          [0, 0, 0.25],
        )
      }
    },
  },
  user: {
    skin: '#edc09a',
    brow: '#33241b',
    smile: 'smile',
    coat: '#8c4530',
    shirt: '#efe6d2',
    opening: 130,
    button: '#2b1d12',
    pants: '#3d4654',
    size: [1, 1],
    dress: ({ head }) => {
      const hair = paint('#33241b')
      hairCap(head, hair, 0.72)
      part(head, softBox(0.4, 0.09, 0.13, 0.04), hair, [0.03, 0.49, 0.175], [0.3, 0, -0.14])
    },
  },
}

export function getAvatarLook(speakerId: string): AvatarLook {
  return LOOKS[speakerId] ?? LOOKS.user!
}

function canvasTexture(
  width: number,
  height: number,
  scale: number,
  draw: (ctx: CanvasRenderingContext2D) => void,
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas')
  canvas.width = width * scale
  canvas.height = height * scale
  const ctx = canvas.getContext('2d')
  if (ctx) {
    ctx.scale(scale, scale)
    draw(ctx)
  }
  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 4
  return tex
}

/** Face wrapped around the head; the middle of the picture looks forward */
export function createFaceTexture(look: AvatarLook, mood: RobloxFaceMood): THREE.CanvasTexture {
  return canvasTexture(1024, 512, 0.5, (ctx) => {
    const cx = 512
    const ey = 232
    const dark = '#231a15'
    ctx.fillStyle = look.skin
    ctx.fillRect(0, 0, 1024, 512)
    ctx.lineCap = 'round'

    ctx.fillStyle = 'rgba(190, 80, 50, 0.13)'
    for (const s of [-1, 1]) {
      ctx.beginPath()
      ctx.ellipse(cx + s * 98, ey + 66, 32, 22, 0, 0, Math.PI * 2)
      ctx.fill()
    }
    if (look.beard) {
      ctx.fillStyle = look.beard
      ctx.beginPath()
      ctx.moveTo(cx - 262, 512)
      ctx.lineTo(cx - 262, ey + 10)
      ctx.quadraticCurveTo(cx - 190, ey + 60, cx - 96, ey + 62)
      ctx.quadraticCurveTo(cx - 40, ey + 40, cx, ey + 58)
      ctx.quadraticCurveTo(cx + 40, ey + 40, cx + 96, ey + 62)
      ctx.quadraticCurveTo(cx + 190, ey + 60, cx + 262, ey + 10)
      ctx.lineTo(cx + 262, 512)
      ctx.fill()
    }

    const lift = mood === 'thinking' ? 12 : 0
    for (const s of [-1, 1]) {
      const ex = cx + s * 60
      if (mood === 'blink') {
        ctx.strokeStyle = dark
        ctx.lineWidth = 8
        ctx.beginPath()
        ctx.moveTo(ex - 18, ey)
        ctx.quadraticCurveTo(ex, ey + 11, ex + 18, ey)
        ctx.stroke()
      } else {
        // Eyes drift up and aside while thinking
        const lookX = mood === 'thinking' ? 7 : 0
        const lookY = mood === 'thinking' ? -5 : 0
        ctx.fillStyle = dark
        ctx.beginPath()
        ctx.ellipse(ex + lookX, ey + lookY, 13, 19, 0, 0, Math.PI * 2)
        ctx.fill()
        ctx.fillStyle = '#ffffff'
        ctx.beginPath()
        ctx.arc(ex + lookX + 5, ey + lookY - 7, 4, 0, Math.PI * 2)
        ctx.fill()
      }
      const up = s > 0 ? (look.raise ?? 0) + lift : 0
      ctx.strokeStyle = look.brow
      ctx.lineWidth = look.browWidth ?? 10
      ctx.beginPath()
      ctx.moveTo(ex - 28, ey - 44 - up)
      ctx.quadraticCurveTo(ex, ey - 56 - up, ex + 28, ey - 44 - up)
      ctx.stroke()
    }

    const my = ey + (look.mouthDrop ?? 0)
    const lip = look.beard ? '#d9a08a' : '#6b3324'
    ctx.strokeStyle = lip
    ctx.lineWidth = 7
    ctx.beginPath()
    if (mood === 'speaking') {
      ctx.fillStyle = '#5a1f19'
      ctx.ellipse(cx, my + 92, 27, 20, 0, 0, Math.PI * 2)
      ctx.fill()
      ctx.stroke()
      ctx.fillStyle = '#f6f1e6'
      ctx.fillRect(cx - 17, my + 76, 34, 8)
      return
    }
    if (mood === 'thinking') {
      ctx.moveTo(cx - 16, my + 90)
      ctx.quadraticCurveTo(cx + 4, my + 82, cx + 22, my + 90)
    } else if (look.smile === 'smirk') {
      ctx.moveTo(cx - 24, my + 92)
      ctx.quadraticCurveTo(cx + 12, my + 98, cx + 36, my + 78)
    } else if (look.smile === 'flat') {
      ctx.moveTo(cx - 24, my + 90)
      ctx.lineTo(cx + 24, my + 88)
    } else if (look.smile === 'grin') {
      ctx.fillStyle = '#ffffff'
      ctx.moveTo(cx - 40, my + 74)
      ctx.quadraticCurveTo(cx, my + 122, cx + 40, my + 74)
      ctx.closePath()
      ctx.fill()
    } else {
      ctx.moveTo(cx - 28, my + 82)
      ctx.quadraticCurveTo(cx, my + 102, cx + 28, my + 82)
    }
    ctx.stroke()
  })
}

/** Front of the torso: coat, shirt, tie and buttons, or a hoodie */
export function createChestTexture(look: AvatarLook): THREE.CanvasTexture {
  return canvasTexture(384, 480, 0.75, (ctx) => {
    const w = 384
    const h = 480
    const mid = w / 2
    const shade = 'rgba(0, 0, 0, 0.28)'
    ctx.fillStyle = look.coat
    ctx.fillRect(0, 0, w, h)
    // Coarse weave
    ctx.fillStyle = 'rgba(0, 0, 0, 0.05)'
    for (let y = 0; y < h; y += 6) ctx.fillRect(0, y, w, 2)
    ctx.fillStyle = 'rgba(255, 255, 255, 0.035)'
    for (let x = 0; x < w; x += 6) ctx.fillRect(x, 0, 2, h)

    const vee = (color: string, half: number, depth: number) => {
      ctx.fillStyle = color
      ctx.beginPath()
      ctx.moveTo(mid - half, 0)
      ctx.lineTo(mid + half, 0)
      ctx.lineTo(mid, depth)
      ctx.fill()
    }
    ctx.lineCap = 'round'
    if (look.hoodie) {
      ctx.strokeStyle = shade
      ctx.lineWidth = 5
      ctx.beginPath()
      ctx.moveTo(mid, 60)
      ctx.lineTo(mid, h)
      ctx.stroke()
      ctx.strokeRect(62, 300, w - 124, 120)
      vee(look.shirt, 58, 90)
      ctx.strokeStyle = look.shirt
      ctx.lineWidth = 7
      for (const s of [-1, 1]) {
        ctx.beginPath()
        ctx.moveTo(mid + s * 34, 66)
        ctx.lineTo(mid + s * 40, 205 + s * 14)
        ctx.stroke()
      }
      return
    }

    const depth = look.opening ?? 270
    vee(look.shirt, 92, depth)
    if (look.tie) {
      ctx.fillStyle = look.tie
      ctx.beginPath()
      ctx.moveTo(mid - 17, 8)
      ctx.lineTo(mid + 17, 8)
      ctx.lineTo(mid + 11, 40)
      ctx.lineTo(mid + 24, 205)
      ctx.lineTo(mid, 238)
      ctx.lineTo(mid - 24, 205)
      ctx.lineTo(mid - 11, 40)
      ctx.fill()
    }
    ctx.strokeStyle = shade
    ctx.lineWidth = 6
    ctx.beginPath()
    for (const s of [-1, 1]) {
      ctx.moveTo(mid + s * 92, 0)
      ctx.lineTo(mid, depth)
    }
    ctx.lineTo(mid, h)
    ctx.stroke()
    if (look.lapel) {
      ctx.fillStyle = look.lapel
      ctx.lineWidth = 3
      for (const s of [-1, 1]) {
        ctx.beginPath()
        ctx.moveTo(mid + s * 92, 0)
        ctx.lineTo(mid + s * 150, 96)
        ctx.lineTo(mid + s * 104, 118)
        ctx.lineTo(mid, depth)
        ctx.closePath()
        ctx.fill()
        ctx.stroke()
      }
    }
    ctx.fillStyle = look.button
    for (let i = 0; i < 3; i += 1) {
      for (const x of look.doubleBreasted ? [-52, 52] : [18]) {
        ctx.beginPath()
        ctx.arc(mid + x, depth + 34 + i * 58, 8.5, 0, Math.PI * 2)
        ctx.fill()
      }
    }
  })
}
