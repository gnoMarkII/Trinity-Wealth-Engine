import * as THREE from 'three'
import { mergeStaticMeshes } from '../../roundtable/stageMeshMerge'
import { add, box, cylinder, glowing, matte, seededRandom, TAU } from './cityKit'

export type Cup = 'round' | 'season'

/** Height of each cup with the room below it */
export const CUP_ROOM: Record<Cup, number> = { round: 5.5, season: 8.5 }

const OUTLINE = [[0, 0.9], [0.35, 0.95], [0.75, 1.3], [1.15, 1.9], [1.35, 2.7], [1.4, 3.3], [1.25, 3.3], [1.15, 2.7], [0.6, 1.6], [0, 1.4]] as const

/** A golden cup, standing on nothing above the sign of a tower */
export function buildCup(kind: Cup): THREE.Group {
  const cup = new THREE.Group()
  const gold = matte('#f5bd48', { metalness: 0.85, roughness: 0.2, emissive: '#c77f12', emissiveIntensity: 0.55 })
  add(cup, new THREE.LatheGeometry(OUTLINE.map(([x, y]) => new THREE.Vector2(x, y)), 32), gold)
  add(cup, cylinder(0.22, 0.4, 0.8, 16), gold, [0, 0.6, 0])
  add(cup, box(1.5, 0.45, 1.5), matte('#3a2a1e', { roughness: 0.4 }), [0, 0, 0])
  for (const side of [-1, 1]) add(cup, new THREE.TorusGeometry(0.62, 0.12, 8, 24), gold, [side * 1.5, 2.55, 0])
  if (kind === 'season') add(cup, new THREE.TorusGeometry(2.7, 0.08, 8, 60), glowing('#ffd98a', 2.2), [0, 2, 0], [Math.PI / 2, 0, 0], false)
  mergeStaticMeshes(cup)
  cup.scale.setScalar(kind === 'season' ? 1.55 : 1)
  return cup
}

const ROCKETS = 4
const SPARKS = 70
/** Seconds from one rocket to the next, slow enough to be no flicker */
const EVERY = 1.3
const LIFE = ROCKETS * EVERY * 0.6
const COLORS = ['#ffd34d', '#ff8ccb', '#7fe3ff', '#a5f0b5']

/** Fireworks around the tower of the season's champion */
export class Fireworks {
  private readonly group = new THREE.Group()
  private readonly rockets: { points: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>; aims: Float32Array; turn: number }[]
  private readonly rnd = seededRandom(41)

  constructor(scene: THREE.Scene) {
    this.rockets = Array.from({ length: ROCKETS }, (_, i) => {
      const aims = new Float32Array(SPARKS * 3)
      const aim = new THREE.Vector3()
      for (let k = 0; k < SPARKS; k += 1) {
        aim.setFromSphericalCoords(7 + this.rnd() * 3, Math.acos(1 - 2 * this.rnd()), this.rnd() * TAU).toArray(aims, k * 3)
      }
      const geometry = new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(SPARKS * 3), 3))
      const material = new THREE.PointsMaterial({ color: new THREE.Color(COLORS[i % COLORS.length]).multiplyScalar(1.7), size: 1, transparent: true, depthWrite: false })
      const points = new THREE.Points(geometry, material)
      points.frustumCulled = false
      this.group.add(points)
      return { points, aims, turn: -1 }
    })
    this.group.visible = false
    scene.add(this.group)
  }

  /** `over` is the top of the champion's tower; null ends the party. */
  advance(seconds: number, over: THREE.Vector3 | null): void {
    this.group.visible = over != null
    if (!over) return
    this.rockets.forEach((rocket, i) => {
      const { points, aims } = rocket
      const since = seconds + (ROCKETS - i) * EVERY
      const turn = Math.floor(since / (ROCKETS * EVERY))
      const age = (since % (ROCKETS * EVERY)) / LIFE
      if (turn !== rocket.turn) {
        rocket.turn = turn
        const angle = this.rnd() * TAU
        points.position.set(over.x + Math.sin(angle) * 11, over.y + 3 + this.rnd() * 9, over.z + Math.cos(angle) * 11)
      }
      points.visible = age < 1
      if (!points.visible) return
      const spread = 1 - (1 - age) ** 3
      const at = points.geometry.getAttribute('position')
      for (let k = 0; k < SPARKS; k += 1) at.setXYZ(k, aims[k * 3]! * spread, aims[k * 3 + 1]! * spread - age * age * 5, aims[k * 3 + 2]! * spread)
      at.needsUpdate = true
      points.material.opacity = Math.min(1, age * 12) * (1 - age) ** 1.5
    })
  }
}
