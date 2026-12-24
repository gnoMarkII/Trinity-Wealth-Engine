import * as THREE from 'three'
import { describe, expect, it } from 'vitest'
import { SPEAKER_META_MAP } from './personas'
import { WORKSTATION_SLOTS } from './roundtableChoreography'
import { buildCentralHologramProjector } from './roundtableHologram'
import { createRobloxR6Avatar, disposeRobloxR6Avatar } from './roundtableRobloxAvatars'
import { buildRobloxTycoonRoom } from './roundtableRobloxRoom'
import { mergeStaticMeshes } from './stageMeshMerge'
import { describeBar, formatBarDate, resolvePick, type PickUserData } from './stagePicking'

const hit = (userData: PickUserData) => {
  const object = new THREE.Object3D()
  object.userData = userData
  return { object }
}

describe('stage picking', () => {
  it('lets candles and gurus win over the see-through hologram, but not over a nearer desk', () => {
    expect(resolvePick([])).toBeNull()
    expect(resolvePick([hit({}), hit({ holoFocus: true })])).toEqual({ kind: 'holo' })
    expect(resolvePick([hit({ holoFocus: true }), hit({ candleIndex: 0 })])).toEqual({
      kind: 'candle',
      index: 0,
    })
    expect(resolvePick([hit({ holoFocus: true }), hit({ speakerId: 'value_guru' })])).toEqual({
      kind: 'avatar',
      speakerId: 'value_guru',
    })
    expect(
      resolvePick([hit({ workstationSpeakerId: 'value_guru' }), hit({ speakerId: 'value_guru' })]),
    ).toEqual({ kind: 'desk', speakerId: 'value_guru' })
  })

  it('shows the exchange trading day for US, Thai and Japanese daily bars', () => {
    const day = formatBarDate(Date.UTC(2026, 11, 22, 0))
    expect(formatBarDate(Date.parse('2026-12-22T00:00:00-05:00'))).toBe(day)
    expect(formatBarDate(Date.parse('2026-12-22T00:00:00+07:00'))).toBe(day)
    expect(formatBarDate(Date.parse('2026-12-22T00:00:00+09:00'))).toBe(day)
  })

  it('describes a bar with its real prices and currency', () => {
    const info = describeBar(
      { timestamp: 1735016400000, open: 139.4122, high: 141.3, low: 138.07, close: 1139.6, volume: 1 },
      'nvda',
      'USD',
    )
    expect(info.title).toContain('NVDA')
    expect(info.lines.join(' ')).toContain('139.41')
    expect(info.lines.join(' ')).toContain('1,139.60')
    expect(info.lines.join(' ')).toContain('USD')
  })

  it('never exposes placeholder candles as prices, including after real data is cleared', () => {
    const holo = buildCentralHologramProjector()
    const candleHits = () =>
      holo.pickTargets.filter((o) => (o.userData as PickUserData).candleIndex !== undefined)
    expect(candleHits()).toHaveLength(0)
    expect(holo.getCandleBar(0)).toBeNull()

    const candles = Array.from({ length: 20 }, (_, i) => ({
      timestamp: 1_735_000_000_000 + i * 86_400_000,
      open: 100 + i,
      high: 103 + i,
      low: 99 + i,
      close: 102 + i,
      volume: 1000,
    }))
    holo.updateState({ primaryTicker: 'NVDA', stancesBySpeaker: {}, candles })
    expect(candleHits()).toHaveLength(13)
    expect(holo.getCandleBar(0)).toEqual(candles[7])
    expect(holo.getCandleBar(12)).toEqual(candles[19])

    holo.updateState({ primaryTicker: 'MSFT', stancesBySpeaker: {} })
    expect(candleHits()).toHaveLength(0)
    expect(holo.getCandleBar(12)).toBeNull()
    holo.dispose()
  })

  it('gives every desk one hit volume', () => {
    const room = buildRobloxTycoonRoom()
    const desks = room.pickTargets
      .map((o) => (o.userData as PickUserData).workstationSpeakerId)
      .filter(Boolean)
    expect(desks.sort()).toEqual(Object.keys(WORKSTATION_SLOTS).sort())
    room.dispose()
  })
})

describe('static mesh merging', () => {
  it('bakes same-material meshes together without moving them', () => {
    const root = new THREE.Group()
    root.position.set(5, 0, 0)
    const red = () => new THREE.MeshStandardMaterial({ color: 'red' })
    const a = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), red())
    a.position.set(-2, 0, 0)
    const b = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), red())
    b.position.set(3, 0, 0)
    const glass = new THREE.Mesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({ transparent: true }),
    )
    const spinner = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), red())
    a.add(spinner)
    root.add(a, b, glass)
    mergeStaticMeshes(root, new Set([spinner]))

    expect(root.children).toContain(glass)
    expect(root.children).toContain(spinner)
    expect(spinner.position.x).toBeCloseTo(-2)
    const merged = root.children.filter((c) => c !== glass && c !== spinner)
    expect(merged).toHaveLength(1)
    const box = new THREE.Box3().setFromObject(merged[0]!)
    expect(box.min.x).toBeCloseTo(2.5)
    expect(box.max.x).toBeCloseTo(8.5)
  })

  it('keeps each side of a multi-material mesh on its own material', () => {
    const root = new THREE.Group()
    const side = new THREE.MeshStandardMaterial({ color: 'blue' })
    const front = new THREE.MeshStandardMaterial({ color: 'white' })
    root.add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), [side, side, side, side, front, side]))
    mergeStaticMeshes(root)
    const face = root.children.find((c) => (c as THREE.Mesh).material === front) as THREE.Mesh
    const box = new THREE.Box3().setFromObject(face)
    expect(root.children).toHaveLength(2)
    expect(box.min.z).toBeCloseTo(0.5)
    expect(box.max.z).toBeCloseTo(0.5)
  })

  it('keeps an avatar cheap to draw while its face and joints stay separate', () => {
    const avatar = createRobloxR6Avatar(SPEAKER_META_MAP.quality_guru!)
    let meshes = 0
    let faces = 0
    avatar.root.traverse((o) => {
      const mesh = o as THREE.Mesh
      if (!mesh.isMesh) return
      meshes += 1
      if (mesh.material === avatar.faceMaterial) faces += 1
    })
    expect(faces).toBe(1)
    expect(avatar.leftElbow.parent).toBe(avatar.leftArmPivot)
    expect(avatar.leftKnee.parent).toBe(avatar.leftLegPivot)
    expect(meshes).toBeLessThanOrEqual(20)
    disposeRobloxR6Avatar(avatar)
  })
})
