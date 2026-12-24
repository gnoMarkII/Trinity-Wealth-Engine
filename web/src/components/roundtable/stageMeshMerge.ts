import * as THREE from 'three'
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js'

const KEPT_ATTRIBUTES = ['position', 'normal', 'uv']

/** Same-looking opaque materials share one draw call; `unique` ones are changed at runtime */
function materialKey(mat: THREE.Material, unique: ReadonlySet<THREE.Material>): string {
  if (unique.has(mat)) return mat.uuid
  const m = mat as THREE.MeshStandardMaterial
  return [
    m.type,
    m.color?.getHexString(),
    m.roughness,
    m.metalness,
    m.emissive?.getHexString(),
    m.emissiveIntensity,
    m.map?.uuid,
    m.side,
    m.flatShading,
  ].join('|')
}

/** Plain painted surfaces can share a single material once their colour lives in the vertices */
function canBakeColor(mat: THREE.Material): boolean {
  const m = mat as THREE.MeshStandardMaterial
  return (
    m.isMeshStandardMaterial &&
    !m.map &&
    !m.flatShading &&
    m.side === THREE.FrontSide &&
    m.metalness < 0.3 &&
    m.emissive.getHex() === 0
  )
}

function paintVertices(geom: THREE.BufferGeometry, color: THREE.Color): void {
  const count = geom.getAttribute('position').count
  const colors = new Float32Array(count * 3)
  for (let i = 0; i < count; i += 1) color.toArray(colors, i * 3)
  geom.setAttribute('color', new THREE.BufferAttribute(colors, 3))
}

function toPlainGeometry(source: THREE.BufferGeometry, matrix: THREE.Matrix4): THREE.BufferGeometry {
  const geom = source.index ? source.toNonIndexed() : source.clone()
  for (const name of Object.keys(geom.attributes)) {
    if (!KEPT_ATTRIBUTES.includes(name)) geom.deleteAttribute(name)
  }
  geom.applyMatrix4(matrix)
  return geom
}

function sliceGroup(geom: THREE.BufferGeometry, start: number, count: number): THREE.BufferGeometry {
  const part = new THREE.BufferGeometry()
  for (const name of KEPT_ATTRIBUTES) {
    const attr = geom.getAttribute(name) as THREE.BufferAttribute | undefined
    if (!attr) continue
    const size = attr.itemSize
    part.setAttribute(
      name,
      new THREE.BufferAttribute(attr.array.slice(start * size, (start + count) * size), size),
    )
  }
  return part
}

/**
 * Bakes the static opaque meshes under `root` into one mesh per material.
 * With `painted` (a material using vertex colours) plain coloured surfaces collapse into one more.
 * Everything in `keep` (and its children), instanced, invisible or see-through stays untouched.
 */
export function mergeStaticMeshes(
  root: THREE.Object3D,
  keep: ReadonlySet<THREE.Object3D> = new Set(),
  uniqueMaterials: ReadonlySet<THREE.Material> = new Set(),
  painted?: THREE.Material,
): void {
  root.updateMatrixWorld(true)
  const toRoot = root.matrixWorld.clone().invert()
  const buckets = new Map<
    string,
    { material: THREE.Material; cast: boolean; receive: boolean; parts: THREE.BufferGeometry[] }
  >()
  const merged: THREE.Mesh[] = []
  const materialsBefore = new Set<THREE.Material>()

  const visit = (obj: THREE.Object3D) => {
    if (keep.has(obj) || !obj.visible) return
    const mesh = obj as THREE.Mesh
    if (mesh.isMesh && !(mesh as THREE.InstancedMesh).isInstancedMesh) {
      const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material]
      if (materials.every((m) => !m.transparent && m.visible)) {
        const matrix = new THREE.Matrix4().multiplyMatrices(toRoot, mesh.matrixWorld)
        const geom = toPlainGeometry(mesh.geometry, matrix)
        const slices = Array.isArray(mesh.material)
          ? mesh.geometry.groups.map((g) => ({
              material: materials[g.materialIndex ?? 0]!,
              geom: sliceGroup(geom, g.start, g.count),
            }))
          : [{ material: mesh.material, geom }]
        for (const slice of slices) {
          materialsBefore.add(slice.material)
          let material = slice.material
          if (painted && !uniqueMaterials.has(material) && canBakeColor(material)) {
            paintVertices(slice.geom, (material as THREE.MeshStandardMaterial).color)
            material = painted
          }
          const key = `${materialKey(material, uniqueMaterials)}|${mesh.castShadow}|${mesh.receiveShadow}`
          const bucket = buckets.get(key)
          if (bucket) bucket.parts.push(slice.geom)
          else {
            buckets.set(key, {
              material,
              cast: mesh.castShadow,
              receive: mesh.receiveShadow,
              parts: [slice.geom],
            })
          }
        }
        merged.push(mesh)
      }
    }
    for (const child of obj.children) visit(child)
  }
  for (const child of root.children) visit(child)

  const usedMaterials = new Set<THREE.Material>()
  for (const { material, cast, receive, parts } of buckets.values()) {
    const geometry = mergeGeometries(parts)
    for (const part of parts) part.dispose()
    const mesh = new THREE.Mesh(geometry, material)
    mesh.castShadow = cast
    mesh.receiveShadow = receive
    root.add(mesh)
    usedMaterials.add(material)
  }

  for (const mesh of merged) {
    mesh.geometry.dispose()
    // Children that stay (e.g. a kept screen on a merged stand) keep their world placement
    for (const child of [...mesh.children]) {
      if (!merged.includes(child as THREE.Mesh)) root.attach(child)
    }
    mesh.removeFromParent()
  }
  for (const mat of materialsBefore) {
    if (!usedMaterials.has(mat) && !uniqueMaterials.has(mat)) mat.dispose()
  }
}
