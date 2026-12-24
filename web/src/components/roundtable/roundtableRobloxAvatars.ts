import * as THREE from 'three'
import {
  createChestTexture,
  createFaceTexture,
  getAvatarLook,
  paint,
  part,
  softBox,
  type AvatarLook,
  type RobloxFaceMood,
} from './avatarLooks'
import type { SpeakerVisualMeta } from './personas'
import type { RobloxAvatarPose } from './roundtableChoreography'
import { mergeStaticMeshes } from './stageMeshMerge'

export interface RobloxR6AvatarHandle {
  speakerId: string
  look: AvatarLook
  root: THREE.Group
  bodyRoot: THREE.Group
  headPivot: THREE.Group
  leftArmPivot: THREE.Group
  rightArmPivot: THREE.Group
  leftLegPivot: THREE.Group
  rightLegPivot: THREE.Group
  leftElbow: THREE.Group
  rightElbow: THREE.Group
  leftKnee: THREE.Group
  rightKnee: THREE.Group
  headAnchor: THREE.Object3D
  /** Invisible hit volume for hover & click */
  hitMesh: THREE.Mesh
  statusRing: THREE.Mesh
  contactShadow: THREE.Mesh
  faceMaterial: THREE.MeshStandardMaterial
  faceTextures: Record<RobloxFaceMood, THREE.CanvasTexture>
  currentMood: RobloxFaceMood
}

const HIP_HEIGHT = 0.72
const THIGH = 0.34
const UPPER_ARM = 0.28
const HEAD_HEIGHT = 0.472

/** Rounded head with a slight jaw; its picture wraps around like a label on a jar */
function createHeadGeometry(): THREE.BufferGeometry {
  const profile = [
    [0, 0],
    [0.17, 0],
    [0.222, 0.018],
    [0.25, 0.062],
    [0.258, 0.13],
    [0.258, 0.33],
    [0.251, 0.392],
    [0.222, 0.44],
    [0.165, 0.465],
    [0, HEAD_HEIGHT],
  ].map(([x, y]) => new THREE.Vector2(x, y))
  const geom = new THREE.LatheGeometry(profile, 32)
  const pos = geom.getAttribute('position')
  const uv = geom.getAttribute('uv')
  for (let i = 0; i < pos.count; i += 1) uv.setY(i, pos.getY(i) / HEAD_HEIGHT)
  return geom
}

/** Safely disposes an R6 avatar subtree along with all cached facial mood textures */
export function disposeRobloxR6Avatar(avatar: RobloxR6AvatarHandle): void {
  avatar.faceMaterial.map = null
  for (const tex of Object.values(avatar.faceTextures)) {
    tex.dispose()
  }
  disposeObjectSubtree(avatar.root)
}

/** Safely disposes every geometry, material, and texture under a Three.js subtree */
export function disposeObjectSubtree(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh
    if (mesh.geometry) {
      mesh.geometry.dispose()
    }
    const mat = mesh.material
    if (Array.isArray(mat)) {
      for (const m of mat) disposeMaterial(m)
    } else if (mat) {
      disposeMaterial(mat)
    }
  })
}

function disposeMaterial(mat: THREE.Material): void {
  const std = mat as THREE.MeshStandardMaterial & { map?: THREE.Texture | null }
  if (std.map) std.map.dispose()
  mat.dispose()
}

function createContactShadowTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas')
  canvas.width = 64
  canvas.height = 64
  const ctx = canvas.getContext('2d')
  if (ctx) {
    const grad = ctx.createRadialGradient(32, 32, 4, 32, 32, 30)
    grad.addColorStop(0, 'rgba(30, 16, 8, 0.45)')
    grad.addColorStop(0.55, 'rgba(30, 16, 8, 0.20)')
    grad.addColorStop(1, 'rgba(30, 16, 8, 0.0)')
    ctx.fillStyle = grad
    ctx.fillRect(0, 0, 64, 64)
  }
  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.needsUpdate = true
  return tex
}

/** Builds a blocky toy character whose shoulders, elbows, hips and knees all bend */
export function createRobloxR6Avatar(meta: SpeakerVisualMeta): RobloxR6AvatarHandle {
  const root = new THREE.Group()
  root.name = `avatar_${meta.speakerId}`

  const bodyRoot = new THREE.Group()
  root.add(bodyRoot)

  const look = getAvatarLook(meta.speakerId)
  const [wide, tall] = look.size
  const torsoWidth = 0.56 * wide
  const torsoHeight = 0.72 * tall
  const shoulderY = HIP_HEIGHT + torsoHeight - 0.04
  const coatMat = paint(look.coat)
  const sleeveMat = paint(look.sleeve ?? look.coat)
  const pantsMat = paint(look.pants)
  const skinMat = paint(look.skin)
  const cuffMat = paint(look.hoodie ? '#a8701f' : look.shirt)
  const shoeMat = paint(look.shoe ?? '#2a1a12')
  const joint = (parent: THREE.Object3D, x: number, y: number): THREE.Group => {
    const pivot = new THREE.Group()
    pivot.position.set(x, y, 0)
    parent.add(pivot)
    return pivot
  }

  // 1. Legs hang from the hips; the shoes rest at y = 0
  const makeLeg = (x: number) => {
    const hip = joint(bodyRoot, x, HIP_HEIGHT)
    part(hip, softBox(0.25, THIGH + 0.08, 0.26, 0.07), pantsMat, [0, -THIGH / 2, 0])
    const knee = joint(hip, 0, -THIGH)
    part(knee, softBox(0.235, 0.34, 0.24, 0.06), pantsMat, [0, -0.13, 0])
    part(knee, softBox(0.25, 0.12, 0.36, 0.05), shoeMat, [0, -0.32, 0.045])
    return { hip, knee }
  }
  const leftLeg = makeLeg(-0.14)
  const rightLeg = makeLeg(0.14)

  // 2. Torso, with its origin at the hips
  const torsoGroup = joint(bodyRoot, 0, HIP_HEIGHT)
  const frontMat = new THREE.MeshStandardMaterial({
    map: createChestTexture(look),
    roughness: 0.85,
  })
  const torsoMesh = new THREE.Mesh(softBox(torsoWidth, torsoHeight, 0.33 * wide, 0.07), [
    coatMat,
    coatMat,
    coatMat,
    coatMat,
    frontMat, // Chest
    coatMat,
  ])
  torsoMesh.position.y = torsoHeight / 2
  torsoMesh.castShadow = true
  torsoMesh.receiveShadow = true
  torsoGroup.add(torsoMesh)

  // 3. Arms
  const makeArm = (side: -1 | 1) => {
    const shoulder = joint(bodyRoot, side * (torsoWidth / 2 + 0.115), shoulderY)
    part(shoulder, softBox(0.21, 0.36, 0.23, 0.08), sleeveMat, [0, -0.13, 0])
    const elbow = joint(shoulder, 0, -UPPER_ARM)
    part(elbow, softBox(0.19, 0.27, 0.21, 0.07), look.bareForearms ? skinMat : sleeveMat, [0, -0.09, 0])
    part(elbow, softBox(0.2, 0.05, 0.22, 0.02), cuffMat, [0, look.bareForearms ? -0.03 : -0.22, 0])
    part(elbow, softBox(0.165, 0.17, 0.19, 0.07), skinMat, [0, -0.31, 0])
    part(elbow, softBox(0.06, 0.11, 0.07, 0.03), skinMat, [side * -0.085, -0.29, 0.07], [0, 0, side * -0.35])
    return { shoulder, elbow }
  }
  const leftArm = makeArm(-1)
  const rightArm = makeArm(1)

  // 4. Head
  const headPivot = joint(bodyRoot, 0, HIP_HEIGHT + torsoHeight)
  const faceTextures: Record<RobloxFaceMood, THREE.CanvasTexture> = {
    normal: createFaceTexture(look, 'normal'),
    speaking: createFaceTexture(look, 'speaking'),
    thinking: createFaceTexture(look, 'thinking'),
    blink: createFaceTexture(look, 'blink'),
  }
  const faceMaterial = new THREE.MeshStandardMaterial({ map: faceTextures.normal, roughness: 0.62 })
  // Half a turn puts the middle of the face picture at the front (+Z)
  part(headPivot, createHeadGeometry(), faceMaterial, [0, 0.06, 0], [0, Math.PI, 0])
  part(headPivot, new THREE.CylinderGeometry(0.115, 0.13, 0.12, 14), skinMat, [0, 0.02, 0])
  part(headPivot, softBox(0.055, 0.075, 0.07, 0.026), skinMat, [0, 0.27, 0.262])
  for (const s of [-1, 1]) {
    part(headPivot, softBox(0.05, 0.11, 0.08, 0.024), skinMat, [s * 0.26, 0.29, 0])
  }
  look.dress({
    head: headPivot,
    torso: torsoGroup,
    leftArm: leftArm.shoulder,
    rightArm: rightArm.shoulder,
    torsoHeight,
  })

  // Each limb still turns on its own joint, but its pieces share one draw call
  const joints = [leftLeg.knee, rightLeg.knee, leftArm.elbow, rightArm.elbow]
  const paintedMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8 })
  const unique = new Set<THREE.Material>([faceMaterial, paintedMat])
  for (const limb of [
    ...joints,
    leftLeg.hip,
    rightLeg.hip,
    torsoGroup,
    leftArm.shoulder,
    rightArm.shoulder,
    headPivot,
  ]) {
    mergeStaticMeshes(limb, new Set(joints), unique, paintedMat)
  }

  // 5. Soft grounded contact shadow decal under feet + Speaking / Thinking ForceField Ring
  const contactShadow = new THREE.Mesh(
    new THREE.PlaneGeometry(0.95, 0.95),
    new THREE.MeshBasicMaterial({
      map: createContactShadowTexture(),
      transparent: true,
      depthWrite: false,
    }),
  )
  contactShadow.rotation.x = -Math.PI / 2
  contactShadow.position.set(0, 0.022, 0)
  root.add(contactShadow)

  const statusRing = new THREE.Mesh(
    new THREE.RingGeometry(0.46, 0.62, 32),
    new THREE.MeshBasicMaterial({
      color: meta.accentColor,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.85,
    }),
  )
  statusRing.rotation.x = -Math.PI / 2
  statusRing.position.set(0, 0.045, 0)
  statusRing.visible = false
  root.add(statusRing)

  // 6. 3D-to-2D Screen Projection anchor cleanly above crown/hat
  const headAnchor = new THREE.Object3D()
  headAnchor.position.set(0, 2.28, 0)
  root.add(headAnchor)

  const hitMesh = new THREE.Mesh(
    new THREE.BoxGeometry(0.95, 2.1, 0.75),
    new THREE.MeshBasicMaterial({ visible: false }),
  )
  hitMesh.position.set(0, 1.05, 0)
  hitMesh.userData = { speakerId: meta.speakerId }
  root.add(hitMesh)

  return {
    speakerId: meta.speakerId,
    look,
    root,
    bodyRoot,
    headPivot,
    leftArmPivot: leftArm.shoulder,
    rightArmPivot: rightArm.shoulder,
    leftLegPivot: leftLeg.hip,
    rightLegPivot: rightLeg.hip,
    leftElbow: leftArm.elbow,
    rightElbow: rightArm.elbow,
    leftKnee: leftLeg.knee,
    rightKnee: rightLeg.knee,
    headAnchor,
    hitMesh,
    statusRing,
    contactShadow,
    faceMaterial,
    faceTextures,
    currentMood: 'normal',
  }
}

/** How far the body sinks when seated, so the shoes stay on the floor */
const SEATED_DROP = -0.3
/** Shoulder, elbow and outward tilt that lay a seated hand on a desk or table */
const DESK_HAND = [-0.62, -0.95, 0.04] as const
const NO_HABIT = [0, 0, 0] as const

/** Animates Roblox R6 joints smoothly at 60 FPS with pose blending, eye blinking & voice lip-sync */
export function animateRobloxR6Avatar(
  rig: RobloxR6AvatarHandle,
  pose: RobloxAvatarPose,
  elapsedSec: number,
  isSpeaking: boolean,
  isThinking: boolean,
  reducedMotion: boolean,
  headLookYaw = 0,
  dt = 0.016,
  voiceEnergy = 0,
): void {
  const speakerSeed = rig.speakerId.split('').reduce((acc, ch) => acc + ch.charCodeAt(0), 0) % 17
  const blinkCycle = (elapsedSec + speakerSeed * 0.43) % 4.1
  const isBlinking = !reducedMotion && blinkCycle > 3.94

  const speechGate =
    voiceEnergy > 0.02 ? voiceEnergy > 0.14 : Math.sin(elapsedSec * 12) > -0.15
  const desiredMood: RobloxFaceMood = isSpeaking
    ? !reducedMotion && speechGate
      ? 'speaking'
      : isBlinking
        ? 'blink'
        : 'normal'
    : isBlinking
      ? 'blink'
      : isThinking
        ? 'thinking'
        : 'normal'

  if (desiredMood !== rig.currentMood) {
    rig.currentMood = desiredMood
    rig.faceMaterial.map = rig.faceTextures[desiredMood]
    rig.faceMaterial.needsUpdate = true
  }

  // Toggle underfoot Neon status halo (active ONLY for speaking/thinking) and pulse to voice audio energy
  rig.statusRing.visible = isSpeaking || isThinking
  if (rig.statusRing.visible) {
    const audioBoost = isSpeaking && !reducedMotion ? voiceEnergy * 0.16 : 0
    const pulse = reducedMotion ? 1.0 : 0.94 + Math.sin(elapsedSec * 5.2) * 0.08 + audioBoost
    rig.statusRing.scale.set(pulse, pulse, 1)
  }

  const phase = reducedMotion ? 0 : elapsedSec
  const audioAmp = !reducedMotion && isSpeaking ? voiceEnergy : 0

  let targetBodyY = 0
  let targetLegL = 0
  let targetLegR = 0
  let targetArmLX = 0
  let targetArmLZ = 0.05
  let targetArmRX = 0
  let targetArmRZ = -0.05
  let targetElbowL = -0.18
  let targetElbowR = -0.18
  let targetKneeL = 0
  let targetKneeR = 0
  let targetHeadX = 0
  let targetHeadY = 0

  switch (pose) {
    case 'walk': {
      const swing = Math.sin(phase * 9.5) * 0.62
      targetBodyY = Math.abs(Math.cos(phase * 9.5)) * 0.055
      targetLegL = swing
      targetLegR = -swing
      targetArmLX = -swing * 0.85
      targetArmLZ = 0.04
      targetArmRX = swing * 0.85
      targetArmRZ = -0.04
      targetElbowL = -0.4
      targetElbowR = -0.4
      targetKneeL = Math.max(0, swing) * 0.9
      targetKneeR = Math.max(0, -swing) * 0.9
      break
    }

    case 'sit_desk':
    case 'sit_table':
    case 'lounge': {
      const idleBreath = reducedMotion ? 0 : Math.sin(phase * 2.1 + speakerSeed) * 0.012
      targetBodyY = SEATED_DROP + idleBreath
      targetLegL = -Math.PI / 2.05
      targetLegR = -Math.PI / 2.05
      if (pose === 'sit_desk') {
        // Hands rest on the desk unless this guru has a habit of their own
        const bob = Math.sin(phase * 1.6 + speakerSeed) * 0.03
        const [lx, le, lz] = rig.look.deskLeft ?? DESK_HAND
        const [rx, re, rz] = rig.look.deskRight ?? DESK_HAND
        targetArmLX = lx
        targetElbowL = le + bob
        targetArmLZ = lz
        targetArmRX = rx
        targetElbowR = re - bob
        targetArmRZ = -rz
        targetHeadX = 0.06
        targetHeadY = headLookYaw * 0.4
      } else if (pose === 'lounge') {
        targetArmLX = -0.25
        targetArmLZ = 0.06
        targetArmRX = -0.25
        targetArmRZ = -0.06
        targetElbowL = -0.95
        targetElbowR = -0.95
        targetHeadX = 0.08
      } else {
        const scanYaw = reducedMotion ? 0 : Math.sin(phase * 1.1 + speakerSeed) * 0.07
        targetArmLX = DESK_HAND[0]
        targetArmRX = DESK_HAND[0]
        targetElbowL = DESK_HAND[1]
        targetElbowR = DESK_HAND[1]
        targetHeadX = 0.04
        targetHeadY = headLookYaw + scanYaw
      }
      break
    }

    case 'tap_terminal': {
      targetBodyY = SEATED_DROP
      targetLegL = -Math.PI / 2.05
      targetLegR = -Math.PI / 2.05
      const tapL = Math.sin(phase * 10.5) * 0.10
      const tapR = Math.cos(phase * 12.0) * 0.11
      targetArmLX = DESK_HAND[0]
      targetElbowL = DESK_HAND[1] - 0.05 + tapL
      targetArmLZ = -0.08
      targetArmRX = DESK_HAND[0]
      targetElbowR = DESK_HAND[1] - 0.05 + tapR
      targetArmRZ = 0.08
      targetHeadX = 0.18 + Math.sin(phase * 1.8) * 0.06
      targetHeadY = Math.sin(phase * 1.4) * 0.1
      break
    }

    case 'typing': {
      targetBodyY = SEATED_DROP
      targetLegL = -Math.PI / 2.05
      targetLegR = -Math.PI / 2.05
      targetArmLX = DESK_HAND[0]
      targetArmRX = DESK_HAND[0]
      targetElbowL = DESK_HAND[1] - 0.05 + Math.sin(phase * 14) * 0.08
      targetElbowR = DESK_HAND[1] - 0.05 + Math.cos(phase * 14) * 0.08
      targetArmLZ = 0.04
      targetArmRZ = -0.04
      targetHeadX = 0.14
      break
    }

    case 'holo_point': {
      targetBodyY = isSpeaking ? Math.abs(Math.sin(phase * 3.8)) * 0.03 + audioAmp * 0.025 : 0
      const pointSweep = Math.sin(phase * 4.4) * (0.14 + audioAmp * 0.16)
      targetArmRX = -1.45 + pointSweep
      targetArmRZ = -0.22
      targetArmLX = -0.4 - pointSweep * 0.25
      targetElbowL = -0.9
      targetElbowR = -0.12
      targetArmLZ = 0.10
      targetHeadX = -0.10
      targetHeadY = Math.sin(phase * 2.2) * 0.12
      break
    }

    case 'stand_talk':
    case 'duel': {
      targetBodyY = isSpeaking ? Math.abs(Math.sin(phase * 4.2)) * 0.032 + audioAmp * 0.025 : 0
      if (isSpeaking) {
        const gesture = Math.sin(phase * 5.8) * (0.32 + audioAmp * 0.24)
        targetArmRX = -0.7 + gesture * 0.6
        targetElbowR = -0.95 + gesture * 0.7
        targetArmRZ = -0.18
        targetArmLX = -0.3 - gesture * 0.3
        targetElbowL = -0.85 - gesture * 0.3
        targetArmLZ = 0.10
        targetHeadY = Math.sin(phase * 2.6) * 0.09
      } else {
        targetArmLX = pose === 'duel' ? -0.35 : -0.12
        targetArmLZ = 0.08
        targetArmRX = pose === 'duel' ? -0.35 : -0.12
        targetArmRZ = -0.08
        targetHeadY = headLookYaw * 0.5
      }
      break
    }

    case 'calc': {
      targetArmLX = -0.75
      targetArmRX = -0.75
      targetElbowL = -0.75 + Math.sin(phase * 12) * 0.14
      targetElbowR = -0.75 + Math.cos(phase * 12) * 0.14
      targetArmLZ = 0.04
      targetArmRZ = -0.04
      targetHeadX = -0.05
      break
    }

    case 'jump_interject': {
      const jump = reducedMotion ? 0 : Math.abs(Math.sin(phase * 3.8)) * 0.32
      targetBodyY = jump
      targetLegL = jump * 0.3
      targetLegR = -jump * 0.3
      targetArmRX = -2.55 + Math.sin(phase * 6) * 0.18
      targetArmRZ = 0.3
      targetArmLX = -0.25
      targetArmLZ = 0.08
      break
    }

    case 'celebrate': {
      targetBodyY = reducedMotion ? 0 : Math.abs(Math.sin(phase * 4.5)) * 0.16
      // Arms open wide so the hands never cover the face
      targetArmLX = -2.5
      targetArmRX = -2.5
      targetArmLZ = -0.42
      targetArmRZ = 0.42
      targetHeadX = -0.08
      break
    }
  }

  const seated = targetLegL < -1
  if (seated) {
    targetKneeL = -targetLegL
    targetKneeR = -targetLegR
  }
  const [nod, turn, tilt] = rig.look.head ?? NO_HABIT
  targetHeadX += nod
  targetHeadY += turn

  // Smoothly blend joint rotations across poses (snaps cleanly if reducedMotion is enabled)
  const blend = reducedMotion || pose === 'walk' ? 1 : Math.min(1, Math.max(0.12, dt * 13))
  rig.bodyRoot.position.y = THREE.MathUtils.lerp(rig.bodyRoot.position.y, targetBodyY, blend)
  rig.leftLegPivot.rotation.x = THREE.MathUtils.lerp(rig.leftLegPivot.rotation.x, targetLegL, blend)
  rig.rightLegPivot.rotation.x = THREE.MathUtils.lerp(rig.rightLegPivot.rotation.x, targetLegR, blend)
  rig.leftArmPivot.rotation.x = THREE.MathUtils.lerp(rig.leftArmPivot.rotation.x, targetArmLX, blend)
  rig.leftArmPivot.rotation.z = THREE.MathUtils.lerp(rig.leftArmPivot.rotation.z, targetArmLZ, blend)
  rig.rightArmPivot.rotation.x = THREE.MathUtils.lerp(rig.rightArmPivot.rotation.x, targetArmRX, blend)
  rig.rightArmPivot.rotation.z = THREE.MathUtils.lerp(rig.rightArmPivot.rotation.z, targetArmRZ, blend)
  rig.headPivot.rotation.x = THREE.MathUtils.lerp(rig.headPivot.rotation.x, targetHeadX, blend)
  rig.headPivot.rotation.y = THREE.MathUtils.lerp(rig.headPivot.rotation.y, targetHeadY, blend)
  rig.headPivot.rotation.z = tilt
  rig.leftElbow.rotation.x = THREE.MathUtils.lerp(rig.leftElbow.rotation.x, targetElbowL, blend)
  rig.rightElbow.rotation.x = THREE.MathUtils.lerp(rig.rightElbow.rotation.x, targetElbowR, blend)
  rig.leftKnee.rotation.x = THREE.MathUtils.lerp(rig.leftKnee.rotation.x, targetKneeL, blend)
  rig.rightKnee.rotation.x = THREE.MathUtils.lerp(rig.rightKnee.rotation.x, targetKneeR, blend)
}
