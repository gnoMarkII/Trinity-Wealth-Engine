import * as THREE from 'three'

export const TAU = Math.PI * 2

type Triple = [number, number, number]
type StandardOptions = THREE.MeshStandardMaterialParameters

/** Repeatable random numbers in 0..1, so the city looks the same on every visit */
export function seededRandom(seed: number): () => number {
  let state = seed
  return () => (state = (state * 16_807) % 2_147_483_647) / 2_147_483_647
}

export const matte = (color: THREE.ColorRepresentation, options: StandardOptions = {}) =>
  new THREE.MeshStandardMaterial({ color, roughness: 0.7, ...options })

/** Brighter than white, which is what the bloom pass picks up */
export const glowing = (color: THREE.ColorRepresentation, strength: number) =>
  new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(strength) })

export const box = (x: number, y: number, z: number) => new THREE.BoxGeometry(x, y, z)
export const cylinder = (top: number, bottom: number, height: number, sides = 48) =>
  new THREE.CylinderGeometry(top, bottom, height, sides)
export const ball = (radius: number) => new THREE.SphereGeometry(radius, 20, 14)

export function add<M extends THREE.Material>(
  parent: THREE.Object3D,
  geometry: THREE.BufferGeometry,
  material: M,
  at: Triple = [0, 0, 0],
  turn: Triple = [0, 0, 0],
  shadow = true,
): THREE.Mesh<THREE.BufferGeometry, M> {
  const mesh = new THREE.Mesh(geometry, material)
  mesh.position.set(...at)
  mesh.rotation.set(...turn)
  mesh.castShadow = mesh.receiveShadow = shadow
  parent.add(mesh)
  return mesh
}

/** Places `count` copies of one shape with a single draw call */
export function scatter(
  parent: THREE.Object3D,
  geometry: THREE.BufferGeometry,
  material: THREE.Material,
  count: number,
  place: (copy: THREE.Object3D, index: number) => void,
): THREE.InstancedMesh {
  const mesh = new THREE.InstancedMesh(geometry, material, count)
  const copy = new THREE.Object3D()
  for (let i = 0; i < count; i += 1) {
    place(copy, i)
    copy.updateMatrix()
    mesh.setMatrixAt(i, copy.matrix)
  }
  mesh.frustumCulled = false
  parent.add(mesh)
  return mesh
}

export function painted(width: number, height: number, draw: (ctx: CanvasRenderingContext2D) => void): THREE.CanvasTexture {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('2D canvas is not available')
  draw(ctx)
  const texture = new THREE.CanvasTexture(canvas)
  texture.colorSpace = THREE.SRGBColorSpace
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping
  texture.anisotropy = 4
  return texture
}

interface Facade {
  columns: number
  rows: number
  wall: string
  glass: string
  lit: string[]
}

/** A wall of windows, about half of them lit after dark */
export function facade({ columns, rows, wall, glass, lit }: Facade, rnd: () => number, options: StandardOptions = {}) {
  const lamps = Array.from({ length: columns * rows }, () => (rnd() < 0.5 ? rnd() : null))
  const width = 256 / columns
  const height = 256 / rows
  const draw = (dark: boolean) =>
    painted(256, 256, (ctx) => {
      ctx.fillStyle = dark ? '#000' : wall
      ctx.fillRect(0, 0, 256, 256)
      lamps.forEach((lamp, i) => {
        ctx.globalAlpha = dark && lamp != null ? 0.55 + lamp * 0.45 : 1
        ctx.fillStyle = !dark ? glass : lamp == null ? '#000' : lit[Math.floor(lamp * lit.length)]!
        ctx.fillRect((i % columns) * width + width * 0.14, Math.floor(i / columns) * height + height * 0.2, width * 0.72, height * 0.6)
      })
    })
  return matte('#fff', { map: draw(false), emissiveMap: draw(true), emissive: 0xffffff, ...options })
}

/** The turn from one direction to another, the short way round */
export function shortTurn(from: number, to: number): number {
  return Math.atan2(Math.sin(to - from), Math.cos(to - from))
}

/** Puts `at` on the way from one place to another round the middle of the world, `share` of the way along */
export function swing(at: THREE.Vector3, from: THREE.Vector3, to: THREE.Vector3, share: number): void {
  const start = Math.atan2(from.x, from.z)
  const angle = start + shortTurn(start, Math.atan2(to.x, to.z)) * share
  const away = THREE.MathUtils.lerp(Math.hypot(from.x, from.z), Math.hypot(to.x, to.z), share)
  at.set(Math.sin(angle) * away, THREE.MathUtils.lerp(from.y, to.y, share), Math.cos(angle) * away)
}

export function disposeTree(root: THREE.Object3D): void {
  const materials = new Set<THREE.Material>()
  root.traverse((object) => {
    const mesh = object as THREE.Mesh
    mesh.geometry?.dispose()
    if ((mesh as THREE.InstancedMesh).isInstancedMesh) (mesh as THREE.InstancedMesh).dispose()
    if (mesh.material) for (const m of [mesh.material].flat()) materials.add(m)
  })
  for (const material of materials) {
    for (const value of Object.values(material)) if (value instanceof THREE.Texture) value.dispose()
    material.dispose()
  }
}
