import type { Vec3 } from './roundtableChoreography'

/** Pixels of the stage covered by floating HUD panels on each side */
export interface StageInsets {
  left: number
  right: number
  top: number
  bottom: number
}

export interface StageView {
  pos: Vec3
  target: Vec3
}

export const NO_INSETS: StageInsets = { left: 0, right: 0, top: 0, bottom: 0 }

const MIN_FREE_WIDTH = 0.36
const MIN_FREE_HEIGHT = 0.26

/** Shrinks opposing insets together so panels can never squeeze the scene into a sliver */
export function normalizeInsets(raw: StageInsets, width: number, height: number): StageInsets {
  const limit = (a: number, b: number, size: number, minFree: number): [number, number] => {
    const first = Math.max(0, a)
    const second = Math.max(0, b)
    const allowed = Math.max(0, size * (1 - minFree))
    const total = first + second
    if (total <= allowed || total === 0) return [first, second]
    return [(first * allowed) / total, (second * allowed) / total]
  }
  const [left, right] = limit(raw.left, raw.right, width, MIN_FREE_WIDTH)
  const [top, bottom] = limit(raw.top, raw.bottom, height, MIN_FREE_HEIGHT)
  return { left, right, top, bottom }
}

/**
 * Reads how much of the stage each `data-stage-inset` panel covers.
 * Panels opt in from the page layout, so collapsing one simply frees its space.
 */
export function measureStageInsets(stage: HTMLElement): StageInsets {
  const root = stage.closest('[data-stage-hud-root]')
  if (!root) return NO_INSETS
  const box = stage.getBoundingClientRect()
  const out = { ...NO_INSETS }
  for (const el of root.querySelectorAll<HTMLElement>('[data-stage-inset]')) {
    const r = el.getBoundingClientRect()
    if (r.width === 0 || r.height === 0) continue
    switch (el.dataset.stageInset) {
      case 'left':
        out.left = Math.max(out.left, r.right - box.left)
        break
      case 'right':
        out.right = Math.max(out.right, box.right - r.left)
        break
      case 'top':
        out.top = Math.max(out.top, r.bottom - box.top)
        break
      case 'bottom':
        out.bottom = Math.max(out.bottom, box.bottom - r.top)
        break
    }
  }
  return out
}

/**
 * Closest camera along `direction` (scene -> camera) that keeps every point inside the
 * centred `freeW` x `freeH` fraction of the frame.
 */
export function fitViewToPoints(
  points: readonly Vec3[],
  direction: Vec3,
  fovDeg: number,
  aspect: number,
  freeW: number,
  freeH: number,
  minDistance = 0,
): StageView {
  const len = Math.hypot(direction.x, direction.y, direction.z) || 1
  const f = { x: -direction.x / len, y: -direction.y / len, z: -direction.z / len }
  // right = forward x worldUp, up = right x forward
  const rl = Math.hypot(f.x, f.z) || 1
  const r = { x: -f.z / rl, y: 0, z: f.x / rl }
  const u = { x: -r.z * f.y, y: r.z * f.x - r.x * f.z, z: r.x * f.y }

  const tanH = Math.tan((fovDeg * Math.PI) / 360)
  const ty = tanH * freeH
  const tx = tanH * aspect * freeW

  let maxR = -Infinity
  let maxL = -Infinity
  let maxT = -Infinity
  let maxB = -Infinity
  let depthSum = 0
  for (const p of points) {
    const a = p.x * r.x + p.z * r.z
    const b = p.x * u.x + p.y * u.y + p.z * u.z
    const c = p.x * f.x + p.y * f.y + p.z * f.z
    maxR = Math.max(maxR, a - c * tx)
    maxL = Math.max(maxL, -a - c * tx)
    maxT = Math.max(maxT, b - c * ty)
    maxB = Math.max(maxB, -b - c * ty)
    depthSum += c
  }
  const A = (maxR - maxL) / 2
  const B = (maxT - maxB) / 2
  const targetC = depthSum / points.length
  const C = Math.min(-(maxR + maxL) / (2 * tx), -(maxT + maxB) / (2 * ty), targetC - minDistance)

  const at = (depth: number): Vec3 => ({
    x: A * r.x + B * u.x + depth * f.x,
    y: B * u.y + depth * f.y,
    z: A * r.z + B * u.z + depth * f.z,
  })
  return { pos: at(C), target: at(targetC) }
}

/** Keeps a label anchored at its bottom-centre fully inside the free part of the stage */
export function clampLabelPosition(
  anchor: { x: number; y: number },
  label: { width: number; height: number },
  stage: { width: number; height: number },
  insets: StageInsets,
  margin = 8,
): { x: number; y: number } {
  const clamp = (v: number, lo: number, hi: number) =>
    lo > hi ? (lo + hi) / 2 : Math.max(lo, Math.min(hi, v))
  const half = label.width / 2
  return {
    x: clamp(anchor.x, insets.left + margin + half, stage.width - insets.right - margin - half),
    y: clamp(anchor.y, insets.top + margin + label.height, stage.height - insets.bottom - margin),
  }
}

interface LabelSize {
  width: number
  height: number
}

/**
 * Places two bottom-centred labels so they never cover each other: side by side as one pair kept
 * inside the free area, or stacked when that area is too narrow for both.
 */
export function arrangeLabelPair(
  a: { x: number; y: number },
  sizeA: LabelSize,
  b: { x: number; y: number },
  sizeB: LabelSize,
  stage: LabelSize,
  insets: StageInsets,
  gap = 8,
  margin = 8,
): [{ x: number; y: number }, { x: number; y: number }] {
  const overlapX = (sizeA.width + sizeB.width) / 2 + gap - Math.abs(a.x - b.x)
  const apartY = a.y <= b.y - sizeB.height || b.y <= a.y - sizeA.height
  if (overlapX <= 0 || apartY) return [a, b]

  const lo = insets.left + margin
  const hi = stage.width - insets.right - margin
  if (sizeA.width + sizeB.width + gap > hi - lo) {
    // The label nearer the viewer keeps its place; the other one sits on top of it
    const aIsLower = a.y >= b.y
    const lower = aIsLower ? a : b
    const lowerSize = aIsLower ? sizeA : sizeB
    const upper = aIsLower ? b : a
    const upperSize = aIsLower ? sizeB : sizeA
    const upperY = lower.y - lowerSize.height - gap
    const down = Math.max(0, insets.top + margin + upperSize.height - upperY)
    const movedLower = { x: lower.x, y: lower.y + down }
    const movedUpper = { x: upper.x, y: upperY + down }
    return aIsLower ? [movedLower, movedUpper] : [movedUpper, movedLower]
  }

  const dir = a.x <= b.x ? -1 : 1
  const ax = a.x + (dir * overlapX) / 2
  const bx = b.x - (dir * overlapX) / 2
  const left = Math.min(ax - sizeA.width / 2, bx - sizeB.width / 2)
  const right = Math.max(ax + sizeA.width / 2, bx + sizeB.width / 2)
  const shift = left < lo ? lo - left : right > hi ? hi - right : 0
  return [
    { x: ax + shift, y: a.y },
    { x: bx + shift, y: b.y },
  ]
}

/**
 * How far the camera may swing around `target` without passing behind the two window walls
 * (one at `wallX` on the left, one at `wallZ` at the back). Zooming in widens the range.
 */
export function orbitAzimuthLimits(
  target: Vec3,
  horizontalRadius: number,
  wallX: number,
  wallZ: number,
): { min: number; max: number } {
  const unit = (v: number) => Math.max(-1, Math.min(1, v / Math.max(horizontalRadius, 0.001)))
  const toLeft = unit(target.x - wallX)
  const toBack = unit(target.z - wallZ)
  if (toLeft >= 1 && toBack >= 1) return { min: -Infinity, max: Infinity }
  const back = Math.acos(-toBack)
  return { min: toLeft >= 1 ? -back : Math.max(-back, -Math.asin(toLeft)), max: back }
}

export interface StageObstacle {
  x: number
  z: number
  radius: number
  height: number
}

interface ClearViewOptions {
  fovDeg: number
  aspect: number
  freeW: number
  freeH: number
  wallX: number
  wallZ: number
}

export function viewDistance({ pos, target }: StageView): number {
  return Math.hypot(pos.x - target.x, pos.y - target.y, pos.z - target.z)
}

const SUBJECT_HALF_WIDTH = 0.45

/** True when the straight line from the camera to `point` runs through the obstacle */
function isBlockedBy(pos: Vec3, point: Vec3, o: StageObstacle, margin = 0): boolean {
  const dx = pos.x - point.x
  const dz = pos.z - point.z
  const lenSq = dx * dx + dz * dz || 1
  const t = Math.max(0, Math.min(1, ((o.x - point.x) * dx + (o.z - point.z) * dz) / lenSq))
  const gap = Math.hypot(point.x + dx * t - o.x, point.z + dz * t - o.z)
  const reach = o.radius + margin
  if (gap > reach) return false
  // The line climbs towards the camera, so the edge nearest the subject is where it is lowest
  const edge = Math.max(0, t - Math.sqrt((reach * reach - gap * gap) / lenSq))
  return point.y + (pos.y - point.y) * edge < o.height
}

/**
 * Picks the view with the clearest look at `subject`. Candidates come favourite first; a later one
 * wins only if it hides less of the subject or keeps bulky foreground out of the picture.
 */
export function pickClearView(
  subject: Vec3,
  obstacles: readonly StageObstacle[],
  candidates: readonly StageView[],
  { fovDeg, aspect, freeW, freeH, wallX, wallZ }: ClearViewOptions,
): StageView {
  const tanH = Math.tan((fovDeg * Math.PI) / 360)
  const samples = [1.95, 1.6, 1.1, 0.7].map((y) => ({ x: subject.x, y, z: subject.z }))

  const cost = (view: StageView, rank: number): number => {
    const { pos, target } = view
    const d = viewDistance(view) || 1
    const f = { x: (target.x - pos.x) / d, y: (target.y - pos.y) / d, z: (target.z - pos.z) / d }
    const rl = Math.hypot(f.x, f.z) || 1
    const r = { x: -f.z / rl, z: f.x / rl }
    const u = { x: -r.z * f.y, y: r.z * f.x - r.x * f.z, z: r.x * f.y }
    const depthOf = (p: Vec3) =>
      (p.x - pos.x) * f.x + (p.y - pos.y) * f.y + (p.z - pos.z) * f.z
    const subjectDepth = depthOf({ ...subject, y: 1.6 })

    let total = rank * 0.06
    if (pos.x < wallX || pos.z < wallZ) total += 20
    for (const o of obstacles) {
      total += samples.filter((s) => isBlockedBy(pos, s, o)).length * 3
      // The middle may be clear while a shoulder is still hidden
      total += samples.filter((s) => isBlockedBy(pos, s, o, SUBJECT_HALF_WIDTH)).length * 0.6
      const head = { x: o.x, y: o.height * 0.85, z: o.z }
      const depth = depthOf(head)
      if (depth >= subjectDepth - 0.4) continue
      if (depth < 1) {
        // Beside or behind the lens is fine unless the camera sits right on top of someone
        if (Math.hypot(pos.x - o.x, pos.z - o.z) < o.radius + 0.6 && pos.y < o.height + 0.6) total += 6
        continue
      }
      const sx = ((head.x - pos.x) * r.x + (head.z - pos.z) * r.z) / (depth * tanH * aspect)
      const sy =
        ((head.x - pos.x) * u.x + (head.y - pos.y) * u.y + (head.z - pos.z) * u.z) / (depth * tanH)
      const size = o.radius / (depth * tanH)
      if (Math.abs(sx) < freeW + size / aspect && Math.abs(sy) < freeH + size) total += size * 3
    }
    return total
  }

  let best = candidates[0]!
  let bestCost = Infinity
  candidates.forEach((view, i) => {
    const c = cost(view, i)
    if (c < bestCost) {
      best = view
      bestCost = c
    }
  })
  return best
}
