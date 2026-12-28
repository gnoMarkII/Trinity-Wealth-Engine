import * as THREE from 'three'
import { mergeStaticMeshes } from '../../roundtable/stageMeshMerge'
import { add, ball, box, cylinder, glowing, matte, TAU } from './cityKit'

const gold = () => matte('#f0b64a', { metalness: 0.9, roughness: 0.22, emissive: '#7a4b00', emissiveIntensity: 0.4 })

/** The sign of an AI contestant, about 2 wide each way. It stands on its tower. */
const EMBLEMS: Record<string, (sign: THREE.Group, color: string) => void> = {
  // A coin
  'ai-value': (sign, color) => {
    add(sign, cylinder(2, 2, 0.45, 40), gold(), [0, 0, 0], [Math.PI / 2, 0, 0])
    add(sign, new THREE.TorusGeometry(2, 0.14, 8, 48), glowing(color, 2.2), [0, 0, 0], [0, 0, 0], false)
    for (const z of [-0.26, 0.26]) add(sign, box(1.1, 1.1, 0.08), glowing('#ffe9b0', 1.5), [0, 0, z], [0, 0, Math.PI / 4], false)
  },
  // A rocket
  'ai-growth': (sign, color) => {
    const hull = matte('#fff3f8', { roughness: 0.3, metalness: 0.2 })
    const paint = matte(color, { roughness: 0.4 })
    add(sign, cylinder(0.8, 0.95, 2.2, 24), hull, [0, 0, 0])
    add(sign, new THREE.ConeGeometry(0.8, 1.3, 24), paint, [0, 1.75, 0])
    for (let i = 0; i < 3; i += 1) add(sign, box(0.14, 1.1, 1), paint, [Math.sin((i / 3) * TAU) * 1.15, -0.8, Math.cos((i / 3) * TAU) * 1.15], [0, (i / 3) * TAU, 0])
    add(sign, ball(0.36), glowing('#9fe8ff', 1.6), [0, 0.45, 0.68], [0, 0, 0], false)
    add(sign, new THREE.ConeGeometry(0.6, 1.4, 16), glowing('#ffb347', 2.6), [0, -1.8, 0], [Math.PI, 0, 0], false)
  },
  // A shield with a star
  'ai-quality': (sign, color) => {
    const shape = new THREE.Shape()
    shape.moveTo(0, 2)
    shape.quadraticCurveTo(0.9, 1.6, 1.7, 1.6)
    shape.quadraticCurveTo(1.7, -0.9, 0, -2)
    shape.quadraticCurveTo(-1.7, -0.9, -1.7, 1.6)
    shape.quadraticCurveTo(-0.9, 1.6, 0, 2)
    add(sign, new THREE.ExtrudeGeometry(shape, { depth: 0.4, bevelSize: 0.1, bevelThickness: 0.1 }), matte(color, { metalness: 0.6, roughness: 0.25 }), [0, 0, -0.2])
    for (const z of [-0.36, 0.36]) add(sign, new THREE.CircleGeometry(0.85, 5), glowing('#e4fbff', 1.7), [0, 0.2, z], [0, z < 0 ? Math.PI : 0, 0], false)
  },
  // A globe
  'ai-macro': (sign, color) => {
    add(sign, new THREE.IcosahedronGeometry(1.45, 2), matte('#2f7fb8', { roughness: 0.35, metalness: 0.2, emissive: '#0c3350', emissiveIntensity: 0.8 }))
    const land = matte('#7fc46a', { roughness: 0.9, flatShading: true })
    for (const [x, y, z, size] of [[0.9, 0.6, 0.8, 0.65], [-1, -0.2, 0.75, 0.6], [0.2, -0.9, -0.95, 0.65], [-0.5, 0.9, -0.85, 0.55]] as const) {
      add(sign, new THREE.IcosahedronGeometry(size, 1), land, [x, y, z])
    }
    for (const tilt of [0.35, -0.5]) add(sign, new THREE.TorusGeometry(2, 0.07, 8, 60), glowing(color, 3), [0, 0, 0], [Math.PI / 2 + tilt, tilt, 0], false)
  },
}

export function addEmblem(parent: THREE.Object3D, id: string, color: string, at: [number, number, number], scale: number): THREE.Group {
  const sign = new THREE.Group()
  EMBLEMS[id]?.(sign, color)
  mergeStaticMeshes(sign)
  sign.position.set(...at)
  sign.scale.setScalar(scale)
  parent.add(sign)
  return sign
}
