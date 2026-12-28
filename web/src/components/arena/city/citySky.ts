import * as THREE from 'three'
import { Water } from 'three/examples/jsm/objects/Water.js'
import { painted, scatter, seededRandom, TAU } from './cityKit'

export type CityMood = 'day' | 'dusk' | 'night' | 'storm'

const COLORS = ['high', 'middle', 'low', 'disc', 'light', 'sea'] as const
const LEVELS = ['sun', 'fill', 'windows', 'stars', 'clouds', 'reflections', 'bloom', 'beams', 'fog', 'rain'] as const

type Mood = Record<(typeof COLORS)[number], string> & Record<(typeof LEVELS)[number], number> & { from: [number, number, number] }

const MOODS: Record<CityMood, Mood> = {
  day: {
    high: '#2f7fcf', middle: '#9fd0ee', low: '#e6f3f7', disc: '#fff3d6', light: '#fff3df', sea: '#1d7f97', from: [0.55, 0.8, 0.45],
    sun: 3.4, fill: 0.7, windows: 0.1, stars: 0, clouds: 0.75, reflections: 0.9, bloom: 0.2, beams: 0, fog: 0.0014, rain: 0,
  },
  dusk: {
    high: '#33246b', middle: '#e8697a', low: '#ffb27a', disc: '#ffb065', light: '#ffb078', sea: '#4a3566', from: [-0.84, 0.13, 0.52],
    sun: 2.7, fill: 0.75, windows: 0.75, stars: 0.35, clouds: 0.2, reflections: 0.8, bloom: 0.45, beams: 0.2, fog: 0.003, rain: 0,
  },
  night: {
    high: '#070a20', middle: '#231b52', low: '#5a3570', disc: '#b9c8ff', light: '#a9b9ff', sea: '#151a3c', from: [0.6, 0.42, -0.6],
    sun: 0.8, fill: 0.55, windows: 1.3, stars: 1, clouds: 0.12, reflections: 0.5, bloom: 0.45, beams: 1, fog: 0.003, rain: 0,
  },
  storm: {
    high: '#12151f', middle: '#39424f', low: '#6a7480', disc: '#5a6470', light: '#b4c2d6', sea: '#1b2a33', from: [0.3, 0.7, -0.5],
    sun: 0.9, fill: 0.75, windows: 1.1, stars: 0, clouds: 0.95, reflections: 0.5, bloom: 0.4, beams: 0, fog: 0.0065, rain: 1,
  },
}

const SKY_VERTEX = 'varying vec3 dir; void main() { dir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }'
const SKY_FRAGMENT = `
  uniform vec3 high; uniform vec3 middle; uniform vec3 low; uniform vec3 disc; uniform vec3 toSun;
  varying vec3 dir;
  void main() {
    vec3 n = normalize(dir);
    float h = max(n.y, 0.0);
    vec3 c = mix(low, middle, smoothstep(0.0, 0.14, h));
    c = mix(c, high, smoothstep(0.1, 0.62, h));
    float near = max(dot(n, normalize(toSun)), 0.0);
    c += disc * (smoothstep(0.9975, 0.9985, near) * 2.6 + pow(near, 40.0) * 0.45 + pow(near, 6.0) * 0.22);
    gl_FragColor = vec4(c, 1.0);
  }`

export interface CitySky {
  setMood: (mood: CityMood) => void
  /** Moves the light towards the chosen mood; `step` 1 goes there at once */
  advance: (step: number) => void
  animate: (seconds: number) => void
  /** The sea mirrors the city only on frames where this is set */
  mirror: (on: boolean) => void
  bloom: () => number
  dispose: () => void
}

export function buildSky(scene: THREE.Scene, renderer: THREE.WebGLRenderer, walls: () => THREE.MeshStandardMaterial[]): CitySky {
  const rnd = seededRandom(11)
  const now = {
    colors: Object.fromEntries(COLORS.map((key) => [key, new THREE.Color()])) as Record<(typeof COLORS)[number], THREE.Color>,
    levels: Object.fromEntries(LEVELS.map((key) => [key, 0])) as Record<(typeof LEVELS)[number], number>,
    from: new THREE.Vector3(0, 1, 0),
  }
  let wanted: CityMood = 'dusk'
  let reflected: CityMood | null = null

  const { high, middle, low, disc } = now.colors
  const skyMaterial = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false, vertexShader: SKY_VERTEX, fragmentShader: SKY_FRAGMENT,
    uniforms: { high: { value: high }, middle: { value: middle }, low: { value: low }, disc: { value: disc }, toSun: { value: now.from } },
  })
  const dome = new THREE.Mesh(new THREE.SphereGeometry(700, 40, 20), skyMaterial)
  dome.frustumCulled = false
  const fog = new THREE.FogExp2(0xffffff, 0.003)
  scene.fog = fog

  const fill = new THREE.HemisphereLight(0xffffff, 0x554466, 1)
  const sun = new THREE.DirectionalLight(0xffffff, 2)
  sun.castShadow = true
  Object.assign(sun.shadow.camera, { left: -68, right: 68, top: 68, bottom: -68, near: 10, far: 330 })
  sun.shadow.mapSize.setScalar(2048)
  sun.shadow.bias = -0.0006
  sun.shadow.normalBias = 0.15
  scene.add(dome, fill, sun)

  // A small sky of its own lights the metal and glass
  const pmrem = new THREE.PMREMGenerator(renderer)
  const reflectedSky = new THREE.Scene()
  reflectedSky.add(new THREE.Mesh(new THREE.SphereGeometry(50, 32, 16), skyMaterial))
  let environment: THREE.WebGLRenderTarget | null = null

  const { sea, mirror } = addSea(scene)
  const stars = addStars(scene, rnd)
  const clouds = addClouds(scene, rnd)
  const beams = addBeams(scene)
  const rain = addRain(scene, rnd)
  let flash = 0

  const white = new THREE.Color('#fff')
  const target = new THREE.Color()
  const towards = new THREE.Vector3()

  const paint = () => {
    const { colors, levels } = now
    fog.color.copy(colors.low).lerp(colors.middle, 0.4)
    fog.density = levels.fog
    sun.position.copy(now.from).normalize().multiplyScalar(165)
    sun.position.y = Math.max(45, sun.position.y)
    sun.color.copy(colors.light)
    sun.intensity = levels.sun
    fill.intensity = levels.fill + flash * 1.6
    fill.color.copy(colors.middle).lerp(white, 0.45)
    for (const wall of walls()) wall.emissiveIntensity = levels.windows
    stars.material.opacity = levels.stars
    clouds.material.opacity = levels.clouds
    clouds.material.color.copy(colors.low).lerp(white, 0.3 + flash * 0.4)
    scene.environmentIntensity = levels.reflections
    beams.material.opacity = levels.beams * 0.07
    rain.material.opacity = levels.rain * 0.35
    rain.mesh.visible = levels.rain > 0.02
    beams.group.visible = levels.beams > 0.02
    const water = sea.material.uniforms
    water.sunDirection!.value.copy(now.from).normalize()
    water.sunColor!.value.copy(colors.disc).multiplyScalar(0.6)
    water.waterColor!.value.copy(colors.sea)
  }

  return {
    setMood: (mood) => {
      wanted = mood
    },
    advance: (step) => {
      const mood = MOODS[wanted]
      for (const key of COLORS) now.colors[key].lerp(target.set(mood[key]), step)
      for (const key of LEVELS) now.levels[key] += (mood[key] - now.levels[key]) * step
      now.from.lerp(towards.set(...mood.from), step)
      paint()
      // Drawing the reflections is slow, so it waits until the light has nearly settled
      if (reflected !== wanted && Math.abs(now.levels.sun - mood.sun) < 0.12) {
        const next = pmrem.fromScene(reflectedSky, 0, 0.1, 100)
        scene.environment = next.texture
        environment?.dispose()
        environment = next
        reflected = wanted
      }
    },
    animate: (s) => {
      sea.material.uniforms.time!.value = s * 0.45
      clouds.group.rotation.y = s * 0.004
      rain.fall(s)
      flash = lightning(s) * now.levels.rain
      beams.group.children.forEach((beam, i) => beam.rotation.set(Math.sin(s * 0.45 + i * 1.7) * 0.38, 0, Math.cos(s * 0.38 + i * 2.1) * 0.38))
    },
    mirror,
    bloom: () => now.levels.bloom,
    dispose: () => {
      environment?.dispose()
      pmrem.dispose()
      sun.dispose()
      reflectedSky.children.forEach((mesh) => (mesh as THREE.Mesh).geometry.dispose())
    },
  }
}

const FLASH_EVERY = 11

/** One soft flash now and then. It never flickers, which could harm people with epilepsy. */
export function lightning(seconds: number): number {
  const since = seconds % FLASH_EVERY
  return seconds < FLASH_EVERY ? 0 : since < 0.15 ? since / 0.15 : Math.exp(-(since - 0.15) * 2.5)
}

function addRain(scene: THREE.Scene, rnd: () => number) {
  const top = 110
  const drops = Array.from({ length: 1400 }, () => ({ x: (rnd() - 0.5) * 190, y: rnd() * top, z: (rnd() - 0.5) * 190, speed: 75 + rnd() * 30 }))
  const material = new THREE.MeshBasicMaterial({ color: '#c8d8ea', transparent: true, depthWrite: false })
  const place = (copy: THREE.Object3D, i: number, seconds: number) => {
    const { x, y, z, speed } = drops[i]!
    copy.position.set(x, top - ((top - y + seconds * speed) % top), z)
  }
  const mesh = scatter(scene, new THREE.BoxGeometry(0.05, 2.4, 0.05), material, drops.length, (copy, i) => place(copy, i, 0))
  const copy = new THREE.Object3D()
  return {
    mesh,
    material,
    fall: (seconds: number) => {
      if (!mesh.visible) return
      drops.forEach((_, i) => {
        place(copy, i, seconds)
        copy.updateMatrix()
        mesh.setMatrixAt(i, copy.matrix)
      })
      mesh.instanceMatrix.needsUpdate = true
    },
  }
}

/** A repeating pattern of small waves */
function waveTexture(): THREE.DataTexture {
  const size = 128
  const waves = [[2, 3, 1, 0.3], [5, -2, 0.7, 1.9], [-4, 7, 0.5, 0.8], [9, 5, 0.35, 2.6], [-11, 8, 0.25, 4], [3, -13, 0.22, 5]] as const
  const data = new Uint8Array(size * size * 4)
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      let dx = 0
      let dy = 0
      for (const [u, v, strength, shift] of waves) {
        const slope = Math.cos(((u * x + v * y) / size) * TAU + shift) * strength * 0.09
        dx += slope * u
        dy += slope * v
      }
      const length = Math.hypot(dx, dy, 1)
      data.set([dx, dy, 1].map((n) => ((n / length) * 0.5 + 0.5) * 255).concat(255), (y * size + x) * 4)
    }
  }
  const texture = new THREE.DataTexture(data, size, size)
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping
  texture.magFilter = THREE.LinearFilter
  texture.minFilter = THREE.LinearMipmapLinearFilter
  texture.generateMipmaps = true
  texture.needsUpdate = true
  return texture
}

function addSea(scene: THREE.Scene): { sea: Water; mirror: (on: boolean) => void } {
  const sea = new Water(new THREE.CircleGeometry(1150, 64), {
    textureWidth: 512, textureHeight: 512, waterNormals: waveTexture(), sunDirection: new THREE.Vector3(0, 1, 0),
    sunColor: 0xffffff, waterColor: 0x102030, distortionScale: 2.6, fog: true,
  })
  sea.rotation.x = -Math.PI / 2
  sea.position.y = -2.2
  sea.material.uniforms.size!.value = 1.6
  scene.add(sea)
  let on = true
  const draw = sea.onBeforeRender
  sea.onBeforeRender = (...args) => {
    if (on) draw.apply(sea, args)
  }
  return { sea, mirror: (next) => void (on = next) }
}

function addStars(scene: THREE.Scene, rnd: () => number) {
  const points = Array.from({ length: 1200 }, () => {
    const angle = rnd() * TAU
    const y = 0.06 + rnd() * 0.94
    const flat = Math.sqrt(1 - y * y)
    return new THREE.Vector3(Math.sin(angle) * flat, y, Math.cos(angle) * flat).multiplyScalar(620)
  })
  const material = new THREE.PointsMaterial({ color: '#fff', size: 1.7, sizeAttenuation: false, transparent: true, fog: false, depthWrite: false })
  const stars = new THREE.Points(new THREE.BufferGeometry().setFromPoints(points), material)
  scene.add(stars)
  return stars
}

function addClouds(scene: THREE.Scene, rnd: () => number) {
  const soft = painted(128, 128, (ctx) => {
    const fade = ctx.createRadialGradient(64, 64, 4, 64, 64, 64)
    fade.addColorStop(0, 'rgba(255,255,255,.75)')
    fade.addColorStop(1, 'rgba(255,255,255,0)')
    ctx.fillStyle = fade
    ctx.fillRect(0, 0, 128, 128)
  })
  const material = new THREE.SpriteMaterial({ map: soft, transparent: true, depthWrite: false, fog: false })
  const group = new THREE.Group()
  for (let i = 0; i < 60; i += 1) {
    const bank = Math.floor(i / 5)
    const puff = new THREE.Sprite(material)
    const angle = (bank / 12) * TAU + rnd() * 0.22
    const radius = 230 + rnd() * 40
    const size = 34 + rnd() * 36
    puff.position.set(Math.sin(angle) * radius, 42 + (bank % 4) * 13 + rnd() * 7, Math.cos(angle) * radius)
    puff.scale.set(size * 2.3, size * 0.3, 1)
    group.add(puff)
  }
  scene.add(group)
  return { group, material }
}

function addBeams(scene: THREE.Scene) {
  const material = new THREE.MeshBasicMaterial({
    color: '#cfe4ff', transparent: true, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending, fog: false, vertexColors: true,
  })
  const shape = new THREE.ConeGeometry(4.5, 95, 20, 1, true).rotateX(Math.PI).translate(0, 47.5, 0)
  // Fades out towards its open end, which can be seen from the stage
  const at = shape.getAttribute('position')
  const fade = Float32Array.from({ length: at.count * 3 }, (_, i) => 1 - at.getY(Math.floor(i / 3)) / 95)
  shape.setAttribute('color', new THREE.BufferAttribute(fade, 3))
  const group = new THREE.Group()
  for (let i = 0; i < 6; i += 1) {
    const beam = new THREE.Mesh(shape, material)
    const angle = (i / 6) * TAU + 0.5
    beam.position.set(Math.sin(angle) * 30, 1, Math.cos(angle) * 30)
    group.add(beam)
  }
  scene.add(group)
  return { group, material }
}
