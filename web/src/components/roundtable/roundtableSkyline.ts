import * as THREE from 'three'
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js'
import type { StageKit } from './stageKit'
import type { StageLightingTheme } from './stageLighting'
import { mergeStaticMeshes } from './stageMeshMerge'

export interface SkylineHandle {
  group: THREE.Group
  clouds: THREE.Group
  applyTheme: (theme: StageLightingTheme) => void
  /** Moves the clouds to where they are at this many seconds */
  drift: (elapsedSec: number) => void
}

const STREET_LEVEL = -62
const BLOCK = 9.5
const CLOUD_SHAPES = 4
const CLOUD_FADE = 8
/** Drawn after the room, so nothing is painted where walls and floor already cover it */
const OUTSIDE = 2

interface Cloud {
  shape: number
  slot: number
  /** The axis it travels along; the other horizontal position stays fixed */
  axis: 'x' | 'z'
  fixed: number
  y: number
  size: number
  speed: number
  range: number
  start: number
  bob: number
}

function createSkyMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms: {
      uZenith: { value: new THREE.Color() },
      uHorizon: { value: new THREE.Color() },
      uSun: { value: new THREE.Color() },
      uSunDir: { value: new THREE.Vector3(0, 1, 0) },
      uHalo: { value: 0 },
    },
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 uZenith; uniform vec3 uHorizon;
      uniform vec3 uSun; uniform vec3 uSunDir; uniform float uHalo;
      varying vec3 vDir;
      void main() {
        vec3 dir = normalize(vDir);
        vec3 color = mix(uHorizon, uZenith, pow(max(dir.y, 0.0), 0.6));
        float near = max(dot(dir, uSunDir), 0.0);
        color = mix(color, uSun, clamp(uHalo * pow(near, 14.0), 0.0, 0.85));
        gl_FragColor = vec4(color, 1.0);
        #include <colorspace_fragment>
      }
    `,
  })
}

/** One wall picture plus a matching picture of only its lit windows for the night */
function createFacade(
  kit: StageKit,
  wall: string,
  glass: string,
  cols: number,
  rows: number,
): THREE.MeshLambertMaterial {
  const windows = Array.from({ length: cols * rows }, () => ({
    shade: 0.55 + kit.rnd() * 0.45,
    lit: kit.rnd() < 0.36,
    warm: kit.rnd() < 0.75,
  }))
  const paintWindows = (
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    draw: (win: (typeof windows)[number]) => string | null,
  ) => {
    const a = w / cols
    const b = h / rows
    windows.forEach((win, i) => {
      const style = draw(win)
      if (!style) return
      ctx.globalAlpha = win.shade
      ctx.fillStyle = style
      ctx.fillRect((i % cols) * a + a * 0.2, Math.floor(i / cols) * b + b * 0.2, a * 0.6, b * 0.58)
    })
    ctx.globalAlpha = 1
  }
  const map = kit.texture(256, 512, (ctx, w, h) => {
    ctx.fillStyle = wall
    ctx.fillRect(0, 0, w, h)
    paintWindows(ctx, w, h, () => glass)
  })
  const emissiveMap = kit.texture(256, 512, (ctx, w, h) => {
    ctx.fillStyle = '#000000'
    ctx.fillRect(0, 0, w, h)
    paintWindows(ctx, w, h, (win) => (win.lit ? (win.warm ? '#ffcf87' : '#dfe8f5') : null))
  })
  return new THREE.MeshLambertMaterial({
    map,
    emissiveMap,
    emissive: '#ffffff',
    emissiveIntensity: 0,
  })
}

function createCloudGeometry(kit: StageKit): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = []
  const puffs = 12 + Math.floor(kit.rnd() * 4)
  for (let i = 0; i < puffs; i += 1) {
    // Even spacing along the length keeps the cloud in one piece; the middle grows tallest
    const u = (i / (puffs - 1)) * 2 - 1 + kit.jit(0.08)
    const core = 1 - Math.abs(u) * 0.72
    const r = core * (0.55 + kit.rnd() * 0.45) + 0.18
    const puff = new THREE.IcosahedronGeometry(1, 2)
    puff.scale(r * 1.1, r * 0.86, r)
    puff.translate(u * 2.9, core * kit.rnd() * 0.85 + r * 0.3, kit.jit(0.9) * core)
    parts.push(puff)
  }
  const cloud = mergeGeometries(parts)
  parts.forEach((p) => p.dispose())
  return cloud
}

/** Everything outside the windows: the tower under the room, the city, the sky and moving clouds */
export function buildSkyline(kit: StageKit, floorW: number, floorD: number): SkylineHandle {
  const group = new THREE.Group()
  group.name = 'skyline'
  const { rnd, jit } = kit

  const skyMat = createSkyMaterial()
  const sky = new THREE.Mesh(new THREE.SphereGeometry(190, 32, 20), skyMat)
  sky.renderOrder = OUTSIDE + 1
  group.add(sky)

  // City blocks, baked into one mesh per wall style
  const city = new THREE.Group()
  const styles: ReadonlyArray<[string, string]> = [
    ['#c9b79a', '#66798a'],
    ['#a8b2b5', '#5a7183'],
    ['#b98f74', '#4f5f6b'],
    ['#d6cfc0', '#7d93a1'],
    ['#8d9aa0', '#4b6070'],
  ]
  const facades = styles.map(([wall, glass], i) =>
    createFacade(kit, wall, glass, 7 + i, 20 + i * 2),
  )
  const roofs = ['#a59680', '#8b9396', '#96745f', '#b5ae9f'].map((c) => kit.paint(c, 0.95))
  const pick = <T,>(list: readonly T[]): T => list[Math.floor(rnd() * list.length)]!
  const cube = new THREE.BoxGeometry(1, 1, 1)

  for (let gx = -12; gx <= 10; gx += 1) {
    for (let gz = -13; gz <= 12; gz += 1) {
      const x = gx * BLOCK + jit(1.6)
      const z = gz * BLOCK + jit(1.6)
      if (Math.abs(x) < 21 && Math.abs(z) < 17) continue
      // Only the far side, seen through the windows, rises above the floor of the room
      let top = -34 + rnd() * 22
      if (z < -30 || x < -34) {
        top = -30 + Math.pow(rnd(), 1.9) * (Math.hypot(x, z) > 60 ? 35 : 26)
      }
      if (z > 8 || x > 18) top = -40 + rnd() * 16
      const height = top - STREET_LEVEL
      const wall = pick(facades)
      const roof = pick(roofs)
      const w = 5 + rnd() * 2.6
      const d = 5 + rnd() * 2.6
      const block = new THREE.Mesh(cube, [wall, wall, roof, roof, wall, wall])
      block.scale.set(w, height, d)
      block.position.set(x, STREET_LEVEL + height / 2, z)
      city.add(block)
      if (rnd() < 0.45) {
        const shed = new THREE.Mesh(cube, roof)
        const h = 1 + rnd() * 2.4
        shed.scale.set(w * 0.5, h, d * 0.5)
        shed.position.set(x, top + h / 2, z)
        city.add(shed)
      }
    }
  }
  const streets = new THREE.Mesh(new THREE.PlaneGeometry(420, 420), kit.paint('#8fa08a', 1))
  streets.rotation.x = -Math.PI / 2
  streets.position.y = STREET_LEVEL
  city.add(streets)

  // The tower this room sits on
  const tower = createFacade(kit, '#b9a88c', '#5d7280', 18, 26)
  const stone = kit.paint('#8f7d63', 0.9)
  const shaft = new THREE.Mesh(new THREE.BoxGeometry(floorW + 0.4, 60, floorD + 0.4), [
    tower,
    tower,
    stone,
    stone,
    tower,
    tower,
  ])
  shaft.position.y = -30.9
  const cornice = new THREE.Mesh(new THREE.BoxGeometry(floorW + 1.3, 0.55, floorD + 1.3), stone)
  cornice.position.y = -0.62
  city.add(shaft, cornice)
  const glowing = [...facades, tower]
  mergeStaticMeshes(
    city,
    new Set(),
    new Set<THREE.Material>(glowing),
    new THREE.MeshLambertMaterial({ vertexColors: true }),
  )
  for (const mesh of city.children) mesh.renderOrder = OUTSIDE
  group.add(city)

  // Clouds share a few shapes, drawn as instances
  const clouds = new THREE.Group()
  clouds.name = 'drifting_clouds'
  const cloudMat = new THREE.MeshLambertMaterial()
  const list: Cloud[] = []
  const send = (axis: Cloud['axis'], count: number, range: number, make: () => Partial<Cloud>) => {
    for (let i = 0; i < count; i += 1) {
      const shape = list.length % CLOUD_SHAPES
      list.push({
        shape,
        slot: Math.floor(list.length / CLOUD_SHAPES),
        axis,
        range,
        start: i / count + rnd() * 0.04,
        bob: rnd() * 6,
        speed: 0.5 + rnd() * 0.5,
        size: 1 + rnd() * 1.1,
        fixed: 0,
        y: 0,
        ...make(),
      })
    }
  }
  // The camera looks down through the windows, so clouds further out must also sit lower
  const outside = (wall: number, depth: number) => {
    const away = rnd() * depth
    return { fixed: wall - away, y: 0.2 - away * 0.42 + jit(1.5), size: 1.5 + rnd() }
  }
  // Past the back windows, past the side windows, then below the open floor edges
  send('x', 8, 50, () => outside(-17.5, 12))
  send('z', 7, 40, () => outside(-21, 11))
  send('x', 4, 52, () => ({ fixed: 15 + rnd() * 8, y: -13 - rnd() * 11 }))
  send('z', 2, 44, () => ({ fixed: 21 + rnd() * 14, y: -9 - rnd() * 13 }))

  const meshes = Array.from({ length: CLOUD_SHAPES }, (_, shape) => {
    const mesh = new THREE.InstancedMesh(
      createCloudGeometry(kit),
      cloudMat,
      list.filter((c) => c.shape === shape).length,
    )
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage)
    mesh.frustumCulled = false
    mesh.renderOrder = OUTSIDE
    clouds.add(mesh)
    return mesh
  })
  group.add(clouds)

  const at = new THREE.Object3D()
  const drift = (elapsedSec: number) => {
    for (const c of list) {
      const span = c.range * 2
      const along = ((c.start * span + elapsedSec * c.speed) % span) - c.range
      const y = c.y + Math.sin(elapsedSec * 0.25 + c.bob) * 0.18
      if (c.axis === 'x') at.position.set(along, y, c.fixed)
      else at.position.set(c.fixed, y, along)
      at.rotation.y = c.axis === 'x' ? 0 : Math.PI / 2
      // Grows in and melts away at the ends of its path, so no cloud pops in or out of view
      const edge = THREE.MathUtils.smoothstep(c.range - Math.abs(along), 0, CLOUD_FADE)
      at.scale.setScalar(c.size * Math.max(edge, 0.001))
      at.updateMatrix()
      meshes[c.shape]!.setMatrixAt(c.slot, at.matrix)
    }
    for (const mesh of meshes) mesh.instanceMatrix.needsUpdate = true
  }
  // Placed once here so they are also in the sky when motion is switched off
  drift(0)

  const applyTheme = (theme: StageLightingTheme) => {
    const u = skyMat.uniforms
    ;(u.uZenith!.value as THREE.Color).set(theme.sky.zenith)
    ;(u.uHorizon!.value as THREE.Color).set(theme.sky.horizon)
    ;(u.uSun!.value as THREE.Color).set(theme.sun.color)
    ;(u.uSunDir!.value as THREE.Vector3).set(...theme.sun.from).normalize()
    u.uHalo!.value = theme.sun.halo
    for (const mat of glowing) mat.emissiveIntensity = theme.cityLights
    cloudMat.color.set(theme.cloud.color)
    cloudMat.emissive.set(theme.cloud.glow)
    cloudMat.emissiveIntensity = theme.cloud.glowIntensity
  }

  return { group, clouds, applyTheme, drift }
}
