import * as THREE from 'three'
import { getSpeakerMeta } from '../../roundtable/personas'
import { animateRobloxR6Avatar, createRobloxR6Avatar, disposeRobloxR6Avatar, type RobloxR6AvatarHandle } from '../../roundtable/roundtableRobloxAvatars'
import { mergeStaticMeshes } from '../../roundtable/stageMeshMerge'
import { add, ball, cylinder, disposeTree, glowing, matte, shortTurn, TAU } from './cityKit'

/** Half the width of the stage */
const RADIUS = 13
/** Distance of the speakers from its middle */
const CIRCLE = 7.4
/** The gurus are built two units tall, too small to be seen among towers */
const SIZE = 3
const PODIUM = 0.45
/** Clear air between the highest roof and the floor of the stage */
const AIR = 12
/** From the floor of the stage to above the heads */
const HEADROOM = 9
const LAMP = 420
/** How quickly heads and lamp follow a new speaker */
const TURN = 5

/** The guru of the council who thinks like this contestant */
const GURUS: Record<string, string> = {
  'ai-value': 'value_guru',
  'ai-growth': 'growth_guru',
  'ai-quality': 'quality_guru',
  'ai-macro': 'macro_tactical_guru',
}

export interface Talker {
  id: string
  color: string
}

interface Speaker {
  id: string
  angle: number
  guru: RobloxR6AvatarHandle
  podium: THREE.Group
}

function makeSpeaker({ id, color }: Talker, angle: number): Speaker {
  const guru = createRobloxR6Avatar({ ...getSpeakerMeta(GURUS[id] ?? id), accentColor: color })
  guru.root.scale.setScalar(SIZE)
  guru.root.position.set(Math.sin(angle) * CIRCLE, PODIUM, Math.cos(angle) * CIRCLE)
  guru.root.rotation.y = angle + Math.PI
  // The stage is above everything the sun's shadows are drawn for
  guru.root.traverse((object) => void (object.castShadow = false))

  const podium = new THREE.Group()
  add(podium, cylinder(2.1, 2.3, PODIUM, 40), matte('#e9dfcf', { roughness: 0.5 }), [0, PODIUM / 2, 0], [0, 0, 0], false)
  add(podium, new THREE.TorusGeometry(2.2, 0.09, 8, 48), glowing(color, 2.2), [0, PODIUM * 0.75, 0], [Math.PI / 2, 0, 0], false)
  podium.position.set(guru.root.position.x, 0, guru.root.position.z)
  return { id, angle, guru, podium }
}

/** The round stage without its speakers. Its floor is at height 0. */
function buildStage(): THREE.Group {
  const stage = new THREE.Group()
  const wood = matte('#7a4c30', { roughness: 0.55 })
  const metal = matte('#3a3550', { metalness: 0.7, roughness: 0.3 })
  const gold = matte('#f0b64a', { metalness: 0.9, roughness: 0.25 })
  const warm = glowing('#ffcf8a', 1.8)
  const ring = (radius: number, thick: number, y: number, material: THREE.Material) =>
    add(stage, new THREE.TorusGeometry(radius, thick, 8, 96), material, [0, y, 0], [Math.PI / 2, 0, 0], false)
  const disc = (radius: number, y: number, material: THREE.Material) =>
    add(stage, new THREE.CircleGeometry(radius, 72), material, [0, y, 0], [-Math.PI / 2, 0, 0], false)

  add(stage, cylinder(RADIUS, RADIUS - 1, 1.1, 96), wood, [0, -0.55, 0], [0, 0, 0], false)
  disc(RADIUS - 2.6, 0.03, matte('#23455c', { roughness: 0.95 }))
  disc(4.6, 0.06, matte('#8c2f39', { roughness: 0.95 }))
  ring(RADIUS - 2.6, 0.08, 0.05, gold)
  ring(4.6, 0.06, 0.07, gold)
  ring(RADIUS, 0.16, -0.1, warm)

  // Seen from the city: the hull that carries it
  add(stage, cylinder(RADIUS - 1.2, 6, 2.2, 64), metal, [0, -2.2, 0], [0, 0, 0], false)
  add(stage, cylinder(6, 1.4, 2.6, 48), metal, [0, -4.6, 0], [0, 0, 0], false)
  ring(RADIUS - 1.6, 0.14, -1.4, warm)
  ring(6.1, 0.14, -3.35, warm)
  add(stage, new THREE.OctahedronGeometry(1.5), glowing('#8fe3ff', 2.2), [0, -6.7, 0], [0, 0, 0], false)
  for (let i = 0; i < 12; i += 1) {
    const angle = (i / 12) * TAU
    const at = (y: number): [number, number, number] => [Math.sin(angle) * (RADIUS - 0.5), y, Math.cos(angle) * (RADIUS - 0.5)]
    add(stage, cylinder(0.08, 0.1, 1.2, 8), gold, at(0.6), [0, 0, 0], false)
    add(stage, ball(0.24), warm, at(1.35), [0, 0, 0], false)
  }

  // A small round table, as in the council
  add(stage, cylinder(0.6, 1.1, 1.9, 24), wood, [0, 0.95, 0], [0, 0, 0], false)
  add(stage, cylinder(2.6, 2.5, 0.3, 48), wood, [0, 2.05, 0], [0, 0, 0], false)
  ring(2.6, 0.07, 2.2, gold)
  mergeStaticMeshes(stage)
  return stage
}

/** A round stage in the sky above the towers, where the AI contestants argue. */
export class Talk {
  private readonly group = new THREE.Group()
  private readonly lamp = new THREE.PointLight('#ffe3bd', 0, 60)
  private readonly lampAt = new THREE.Vector3()
  private readonly gem: THREE.Mesh
  private readonly beam: THREE.Mesh
  private readonly still: boolean
  private speakers: Speaker[] = []
  private speaker: Speaker | undefined
  private height = 0
  private wantedHeight = 0

  constructor(scene: THREE.Scene, still: boolean) {
    this.still = still
    this.group.visible = false
    this.gem = add(this.group, new THREE.OctahedronGeometry(0.75), glowing('#8fe3ff', 1.7), [0, 3.5, 0], [0, 0, 0], false)
    const light = new THREE.MeshBasicMaterial({ color: '#bfeaff', transparent: true, opacity: 0.07, side: THREE.DoubleSide, depthWrite: false })
    this.beam = add(this.group, new THREE.CylinderGeometry(1.2, 7, 1, 40, 1, true).translate(0, -0.5, 0), light, [0, -7.5, 0], [0, 0, 0], false)
    this.lamp.position.set(0, 15, 0)
    this.group.add(buildStage())
    // The lamp stays in the scene: a light that comes and goes makes every material compile again
    scene.add(this.group, this.lamp)
  }

  show(talkers: Talker[], speaker: string | null): void {
    if (talkers.map((t) => t.id).join() !== this.speakers.map((s) => s.id).join()) {
      this.clear()
      this.speakers = talkers.map((talker, i) => makeSpeaker(talker, (i / talkers.length) * TAU + 0.6))
      this.group.add(...this.speakers.flatMap((s) => [s.guru.root, s.podium]))
    }
    this.speaker = this.speakers.find((s) => s.id === speaker)
    this.group.visible = this.speakers.length > 0
    if (this.still) this.animate(0, 0)
  }

  /** Keeps the stage above the highest roof */
  riseOver(roof: number): void {
    this.wantedHeight = roof + AIR
  }

  advance(step: number): void {
    this.height += (this.wantedHeight - this.height) * step
    this.group.position.y = this.height
    this.beam.scale.y = Math.max(1, this.height - 8)
    // They only ever argue at night
    this.lamp.intensity += ((this.speaker ? LAMP : 0) - this.lamp.intensity) * step
    if (this.speaker) {
      const { x, z } = this.speaker.guru.root.position
      this.lamp.position.lerp(this.lampAt.set(x * 1.9, this.height + 14, z * 1.9), step)
    }
  }

  animate(seconds: number, dt: number): void {
    if (!this.group.visible) return
    this.gem.rotation.y = seconds * 0.8
    this.gem.position.y = 3.5 + Math.sin(seconds * 1.4) * 0.15
    const to = this.speaker?.guru.root.position
    for (const each of this.speakers) {
      const { guru, angle } = each
      const speaks = each === this.speaker
      const { position } = guru.root
      // The speaker turns to the viewer, the others to the speaker; between debates they face the table
      const facing = speaks ? angle + 0.3 : to ? Math.atan2(to.x - position.x, to.z - position.z) : angle + Math.PI
      guru.root.rotation.y += shortTurn(guru.root.rotation.y, facing) * (this.still ? 1 : 1 - Math.exp(-dt * TURN))
      animateRobloxR6Avatar(guru, 'stand_talk', seconds, speaks, false, this.still, 0, dt)
    }
  }

  /** The highest point of the stage and its speakers, or 0 without them */
  get top(): number {
    return this.group.visible ? this.wantedHeight + HEADROOM : 0
  }

  /** Where the speaker's words belong, above the head */
  get words(): THREE.Vector3 | null {
    return this.speaker ? this.speaker.guru.root.position.clone().setY(this.height + PODIUM + 2.75 * SIZE) : null
  }

  /** What to look at and from which side, with the speaker in front and the others behind */
  get seat(): { from: THREE.Vector3; aim: THREE.Vector3 } | null {
    if (!this.speaker) return null
    const { x, z } = this.speaker.guru.root.position
    const near = this.speaker.angle + 0.4
    return {
      from: new THREE.Vector3(Math.sin(near), 0.2, Math.cos(near)).normalize(),
      aim: new THREE.Vector3(x * 0.8, this.wantedHeight + 4.6, z * 0.8),
    }
  }

  private clear(): void {
    for (const { guru, podium } of this.speakers) {
      guru.root.removeFromParent()
      podium.removeFromParent()
      disposeRobloxR6Avatar(guru)
      disposeTree(podium)
    }
    this.speakers = []
    this.speaker = undefined
  }

  dispose(): void {
    this.clear()
    this.group.removeFromParent()
    this.lamp.removeFromParent()
    disposeTree(this.group)
  }
}
