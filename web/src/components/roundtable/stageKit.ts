import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'

type Draw = (ctx: CanvasRenderingContext2D, w: number, h: number) => void
type Triple = [number, number, number]
type WoodName = 'walnut' | 'oak' | 'ply' | 'mahogany' | 'pine'

const WOODS: Record<WoodName, { base: string; dark: string; roughness: number }> = {
  walnut: { base: '#5d3a24', dark: '#241208', roughness: 0.42 },
  oak: { base: '#c39a68', dark: '#7b5630', roughness: 0.6 },
  ply: { base: '#d9bd92', dark: '#a98556', roughness: 0.7 },
  mahogany: { base: '#6e3524', dark: '#2c0f08', roughness: 0.38 },
  pine: { base: '#a8763f', dark: '#5d3a18', roughness: 0.6 },
}

export const PAPER = '#f1e8d6'
export const CERAMIC = '#ece6da'
export const INK = '#26221f'
export const LEATHER = '#6d3b26'
export const LEATHER_GREEN = '#2f4536'

export interface StageKit {
  /** Repeatable random number in 0..1, so the room looks the same on every visit */
  rnd: () => number
  /** Repeatable random offset in -a..a */
  jit: (a: number) => number
  brass: THREE.MeshStandardMaterial
  paint: (color: string, roughness?: number) => THREE.MeshStandardMaterial
  wood: (name: WoodName) => THREE.MeshStandardMaterial
  texture: (w: number, h: number, draw: Draw, repeat?: [number, number]) => THREE.CanvasTexture
  printed: (map: THREE.Texture, roughness?: number) => THREE.MeshStandardMaterial
  drawGrain: (
    ctx: CanvasRenderingContext2D,
    rect: [number, number, number, number],
    base: string,
    dark: string,
    lines: number,
  ) => void
  group: (parent: THREE.Object3D, x?: number, y?: number, z?: number, yaw?: number) => THREE.Group
  add: (
    parent: THREE.Object3D,
    geom: THREE.BufferGeometry,
    mat: THREE.Material,
    at: Triple,
    turn?: Triple,
  ) => THREE.Mesh
  /** Box with softly rounded edges, for anything seen up close */
  soft: (
    parent: THREE.Object3D,
    size: Triple,
    mat: THREE.Material,
    at: Triple,
    turn?: Triple,
    radius?: number,
  ) => THREE.Mesh
  /** Plain twelve-triangle box, for paper, slats, legs and books */
  box: (
    parent: THREE.Object3D,
    size: Triple,
    mat: THREE.Material,
    at: Triple,
    turn?: Triple,
  ) => THREE.Mesh
  cylinder: (
    parent: THREE.Object3D,
    top: number,
    bottom: number,
    height: number,
    mat: THREE.Material,
    at: Triple,
    turn?: Triple,
    segments?: number,
  ) => THREE.Mesh
  disposeTextures: () => void
}

/** Shared materials, textures and shape helpers for everything built in the investment room */
export function createStageKit(anisotropy: number): StageKit {
  let seed = 7
  const rnd = () => {
    seed = (seed * 16807) % 2147483647
    return seed / 2147483647
  }
  const jit = (a: number) => (rnd() - 0.5) * 2 * a
  const textures: THREE.Texture[] = []
  const paints = new Map<string, THREE.MeshStandardMaterial>()
  const woods = new Map<WoodName, THREE.MeshStandardMaterial>()

  const texture: StageKit['texture'] = (w, h, draw, repeat) => {
    const canvas = document.createElement('canvas')
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d')
    if (ctx) draw(ctx, w, h)
    const tex = new THREE.CanvasTexture(canvas)
    tex.colorSpace = THREE.SRGBColorSpace
    tex.anisotropy = anisotropy
    if (repeat) {
      tex.wrapS = THREE.RepeatWrapping
      tex.wrapT = THREE.RepeatWrapping
      tex.repeat.set(...repeat)
    }
    textures.push(tex)
    return tex
  }

  const drawGrain: StageKit['drawGrain'] = (ctx, [x, y, w, h], base, dark, lines) => {
    ctx.save()
    ctx.beginPath()
    ctx.rect(x, y, w, h)
    ctx.clip()
    ctx.fillStyle = base
    ctx.fillRect(x, y, w, h)
    ctx.strokeStyle = dark
    for (let i = 0; i < lines; i += 1) {
      const at = y + rnd() * h
      ctx.globalAlpha = 0.04 + rnd() * 0.13
      ctx.lineWidth = 0.6 + rnd() * 1.8
      ctx.beginPath()
      ctx.moveTo(x, at)
      ctx.bezierCurveTo(
        x + w * 0.3,
        at + jit(6),
        x + w * 0.7,
        at + jit(6),
        x + w,
        at + jit(4),
      )
      ctx.stroke()
    }
    ctx.restore()
  }

  const paint: StageKit['paint'] = (color, roughness = 0.8) => {
    const key = `${color}|${roughness}`
    const known = paints.get(key)
    if (known) return known
    const mat = new THREE.MeshStandardMaterial({ color, roughness })
    paints.set(key, mat)
    return mat
  }

  const printed: StageKit['printed'] = (map, roughness = 0.95) =>
    new THREE.MeshStandardMaterial({ map, roughness })

  const wood: StageKit['wood'] = (name) => {
    const known = woods.get(name)
    if (known) return known
    const { base, dark, roughness } = WOODS[name]
    const map = texture(512, 512, (ctx, w, h) => drawGrain(ctx, [0, 0, w, h], base, dark, 170))
    const mat = printed(map, roughness)
    woods.set(name, mat)
    return mat
  }

  const add: StageKit['add'] = (parent, geom, mat, at, turn = [0, 0, 0]) => {
    const mesh = new THREE.Mesh(geom, mat)
    mesh.position.set(...at)
    mesh.rotation.set(...turn)
    mesh.castShadow = true
    mesh.receiveShadow = true
    parent.add(mesh)
    return mesh
  }

  return {
    rnd,
    jit,
    brass: new THREE.MeshStandardMaterial({ color: '#b08a45', roughness: 0.34, metalness: 0.8 }),
    paint,
    wood,
    texture,
    printed,
    drawGrain,
    group: (parent, x = 0, y = 0, z = 0, yaw = 0) => {
      const g = new THREE.Group()
      g.position.set(x, y, z)
      g.rotation.y = yaw
      parent.add(g)
      return g
    },
    add,
    soft: (parent, size, mat, at, turn, radius = 0.025) =>
      add(
        parent,
        new RoundedBoxGeometry(...size, 1, Math.min(radius, ...size.map((s) => s / 2.1))),
        mat,
        at,
        turn,
      ),
    box: (parent, size, mat, at, turn) => add(parent, new THREE.BoxGeometry(...size), mat, at, turn),
    cylinder: (parent, top, bottom, height, mat, at, turn, segments = 20) =>
      add(parent, new THREE.CylinderGeometry(top, bottom, height, segments), mat, at, turn),
    disposeTextures: () => textures.forEach((t) => t.dispose()),
  }
}
