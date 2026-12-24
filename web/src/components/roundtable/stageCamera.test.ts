import * as THREE from 'three'
import { afterEach, describe, expect, it } from 'vitest'
import {
  NO_INSETS,
  arrangeLabelPair,
  clampLabelPosition,
  fitViewToPoints,
  measureStageInsets,
  normalizeInsets,
  orbitAzimuthLimits,
  pickClearView,
} from './stageCamera'

describe('stage camera framing', () => {
  afterEach(() => {
    document.body.innerHTML = ''
  })

  it('keeps every point inside the free part of the frame and touches its edge', () => {
    const points = [
      { x: -10, y: 0, z: 5 },
      { x: 10, y: 2.3, z: 5 },
      { x: 0, y: 0, z: -7 },
      { x: -9, y: 2.3, z: -7 },
    ]
    const freeW = 0.7
    const freeH = 0.5
    const view = fitViewToPoints(points, { x: 0.4, y: 0.6, z: 1 }, 38, 1.4, freeW, freeH)
    const camera = new THREE.PerspectiveCamera(38, 1.4, 0.1, 200)
    camera.position.set(view.pos.x, view.pos.y, view.pos.z)
    camera.lookAt(view.target.x, view.target.y, view.target.z)
    camera.updateMatrixWorld()
    camera.updateProjectionMatrix()

    let used = 0
    for (const p of points) {
      const ndc = new THREE.Vector3(p.x, p.y, p.z).project(camera)
      expect(Math.abs(ndc.x)).toBeLessThanOrEqual(freeW + 1e-6)
      expect(Math.abs(ndc.y)).toBeLessThanOrEqual(freeH + 1e-6)
      used = Math.max(used, Math.abs(ndc.x) / freeW, Math.abs(ndc.y) / freeH)
    }
    expect(used).toBeCloseTo(1, 5)
  })

  it('never moves closer than the minimum distance', () => {
    const view = fitViewToPoints([{ x: 0, y: 1, z: 0 }], { x: 0, y: 0, z: 1 }, 38, 1.5, 1, 1, 6)
    expect(view.pos.z - view.target.z).toBeCloseTo(6, 6)
  })

  it('shrinks oversized panels so part of the scene always stays usable', () => {
    expect(normalizeInsets({ left: 100, right: 50, top: 0, bottom: 0 }, 1000, 800)).toEqual({
      left: 100,
      right: 50,
      top: 0,
      bottom: 0,
    })
    const tight = normalizeInsets({ left: 600, right: 600, top: 500, bottom: 500 }, 1000, 800)
    expect(1000 - tight.left - tight.right).toBeCloseTo(360)
    expect(800 - tight.top - tight.bottom).toBeCloseTo(208)
  })

  it('keeps a wide speech bubble fully on screen and clear of the panels', () => {
    const stage = { width: 1000, height: 700 }
    const insets = { left: 0, right: 200, top: 150, bottom: 100 }
    const bubble = { width: 218, height: 90 }
    const topRight = clampLabelPosition({ x: 990, y: 20 }, bubble, stage, insets)
    expect(topRight.x + 109).toBeLessThanOrEqual(800)
    expect(topRight.y - 90).toBeGreaterThanOrEqual(150)
    const free = clampLabelPosition({ x: 400, y: 400 }, bubble, stage, insets)
    expect(free).toEqual({ x: 400, y: 400 })
  })

  it('moves two overlapping speech bubbles apart without touching separate ones', () => {
    const size = { width: 200, height: 80 }
    const stage = { width: 1000, height: 700 }
    const [a, b] = arrangeLabelPair({ x: 400, y: 300 }, size, { x: 480, y: 320 }, size, stage, NO_INSETS)
    expect(b.x - a.x).toBeCloseTo(208)
    expect((a.x + b.x) / 2).toBeCloseTo(440)
    const far = [{ x: 400, y: 300 }, { x: 420, y: 500 }] as const
    expect(arrangeLabelPair(far[0], size, far[1], size, stage, NO_INSETS)).toEqual(far)
  })

  it('keeps a bubble pair apart at a panel edge and stacks it when space is narrow', () => {
    const size = { width: 200, height: 80 }
    const stage = { width: 1000, height: 700 }
    const edge = { left: 0, right: 200, top: 100, bottom: 0 }
    const [a, b] = arrangeLabelPair({ x: 690, y: 300 }, size, { x: 692, y: 320 }, size, stage, edge)
    expect(b.x + 100).toBeLessThanOrEqual(792)
    expect(b.x - a.x).toBeGreaterThanOrEqual(208)

    const narrow = { left: 300, right: 330, top: 100, bottom: 0 }
    const [c, d] = arrangeLabelPair({ x: 450, y: 200 }, size, { x: 500, y: 230 }, size, stage, narrow)
    expect(d.y - 80 - c.y).toBeGreaterThanOrEqual(8)
    expect(c.y - 80).toBeGreaterThanOrEqual(108)
  })

  it('stops the camera before it swings behind a window wall', () => {
    const target = { x: 1, y: 1, z: 2 }
    const radius = 29
    const { min, max } = orbitAzimuthLimits(target, radius, -13.2, -9.2)
    expect(target.x + Math.sin(min) * radius).toBeCloseTo(-13.2)
    expect(target.z + Math.cos(max) * radius).toBeCloseTo(-9.2)
    expect(orbitAzimuthLimits(target, 5, -13.2, -9.2)).toEqual({ min: -Infinity, max: Infinity })
    const backOnly = orbitAzimuthLimits(target, 12, -13.2, -9.2)
    expect(backOnly.min).toBeCloseTo(-backOnly.max)
  })

  it('swings around someone standing in front of the speaker, and stays put otherwise', () => {
    const subject = { x: 0, y: 0, z: 0 }
    const viewAt = (yaw: number) => ({
      pos: { x: Math.sin(yaw) * 8, y: 3.5, z: Math.cos(yaw) * 8 },
      target: { x: 0, y: 1.1, z: 0 },
    })
    const favourite = viewAt(0.5)
    const other = viewAt(-0.5)
    const opts = { fovDeg: 38, aspect: 1.5, freeW: 0.7, freeH: 0.5, wallX: -13, wallZ: -9 }
    const near = { x: Math.sin(0.5) * 2, z: Math.cos(0.5) * 2, radius: 0.55, height: 2.2 }
    expect(pickClearView(subject, [], [favourite, other], opts)).toBe(favourite)
    expect(pickClearView(subject, [near], [favourite, other], opts)).toBe(other)
    // Someone behind the speaker is no reason to move
    const behind = { x: -near.x * 2, z: -near.z * 2, radius: 0.55, height: 2.2 }
    expect(pickClearView(subject, [behind], [favourite, other], opts)).toBe(favourite)
    // Never from outside the window wall
    expect(pickClearView(subject, [near], [favourite, other], { ...opts, wallX: -2 })).toBe(favourite)
  })

  it('looks from the side at someone working right in front of a tall cabinet', () => {
    const subject = { x: 0, y: 0, z: 0 }
    const cabinet = { x: 0, z: 1.35, radius: 0.75, height: 2.3 }
    const views = [0.55, -0.55, 0.95, 1.35].flatMap((yaw) =>
      [0.5, 0.75, 1.05].map((lift) => ({
        yaw,
        ...fitViewToPoints(
          [{ x: 0, y: 0, z: 0 }, { x: 0, y: 2.2, z: 0 }],
          { x: Math.sin(yaw), y: lift, z: Math.cos(yaw) },
          38, 1.6, 0.6, 0.6, 7.5,
        ),
      })),
    )
    const opts = { fovDeg: 38, aspect: 1.6, freeW: 0.6, freeH: 0.6, wallX: -50, wallZ: -50 }
    expect(pickClearView(subject, [cabinet], views, opts)).toMatchObject({ yaw: 1.35 })
  })

  it('measures only visible panels that opted in', () => {
    document.body.innerHTML = `
      <div data-stage-hud-root>
        <div id="stage"></div>
        <div data-stage-inset="left" id="left"></div>
        <div data-stage-inset="bottom" id="bottom"></div>
        <div data-stage-inset="right" id="hidden"></div>
      </div>`
    const place = (id: string, x: number, y: number, w: number, h: number) => {
      const el = document.getElementById(id)!
      el.getBoundingClientRect = () => new DOMRect(x, y, w, h)
      return el
    }
    const stage = place('stage', 200, 0, 1000, 800)
    place('left', 212, 200, 224, 300)
    place('bottom', 300, 640, 700, 150)
    place('hidden', 0, 0, 0, 0)
    expect(measureStageInsets(stage)).toEqual({ left: 236, right: 0, top: 0, bottom: 160 })
    expect(measureStageInsets(document.createElement('div'))).toEqual(NO_INSETS)
  })
})
