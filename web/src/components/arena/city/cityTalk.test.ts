import * as THREE from 'three'
import { describe, expect, it } from 'vitest'
import { swing } from './cityKit'
import { Talk } from './cityTalk'

const four = ['ai-value', 'ai-growth', 'ai-quality', 'ai-macro'].map((id) => ({ id, color: '#c2263c' }))

describe('Talk', () => {
  it('has no stage without AI contestants', () => {
    const talk = new Talk(new THREE.Scene(), true)
    talk.riseOver(80)
    talk.show([], null)
    expect([talk.top, talk.words, talk.seat]).toEqual([0, null, null])
  })

  it('keeps the stage above the highest roof and shows each AI as its own guru', () => {
    const scene = new THREE.Scene()
    const talk = new Talk(scene, true)
    talk.riseOver(80)
    talk.show(four, null)
    talk.advance(1)
    expect(talk.top).toBeGreaterThan(80)
    expect(talk.words).toBeNull()
    const gurus: string[] = []
    scene.traverse((o) => void (o.name.startsWith('avatar_') && gurus.push(o.name)))
    expect(gurus).toEqual(['avatar_value_guru', 'avatar_growth_guru', 'avatar_quality_guru', 'avatar_macro_tactical_guru'])
    talk.show(four, 'ai-quality')
    expect(talk.words!.y).toBeGreaterThan(80)
    expect(talk.seat!.aim.y).toBeGreaterThan(80)
    talk.dispose()
    expect(scene.children).toHaveLength(0)
  })

  it('turns the characters to a new speaker little by little', () => {
    const scene = new THREE.Scene()
    const talk = new Talk(scene, false)
    talk.show(four, 'ai-value')
    for (let i = 0; i < 200; i += 1) talk.animate(i / 60, 1 / 60)
    const guru = scene.getObjectByName('avatar_growth_guru')!
    const before = guru.rotation.y
    talk.show(four, 'ai-growth')
    talk.animate(4, 1 / 60)
    const first = Math.abs(guru.rotation.y - before)
    for (let i = 0; i < 200; i += 1) talk.animate(4 + i / 60, 1 / 60)
    const all = Math.abs(guru.rotation.y - before)
    expect(all).toBeGreaterThan(1)
    expect(first).toBeLessThan(all * 0.15)
  })

  it('leads the camera round the stage, never through it', () => {
    const at = new THREE.Vector3()
    const from = new THREE.Vector3(0, 90, 20)
    const to = new THREE.Vector3(1, 94, -20)
    for (let share = 0; share <= 1; share += 0.1) {
      swing(at, from, to, share)
      expect(Math.hypot(at.x, at.z)).toBeGreaterThan(19.9)
    }
    swing(at, from, to, 1)
    expect(at.distanceTo(to)).toBeLessThan(1e-9)
  })
})
