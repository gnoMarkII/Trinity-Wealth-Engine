import * as THREE from 'three'
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js'
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js'
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js'
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js'

export interface StagePostFx {
  render: () => void
  setSize: (width: number, height: number, pixelRatio: number) => void
  dispose: () => void
}

/** Optional glow for the high-quality mode. Loaded on demand, never part of the default stage. */
export function createStagePostFx(
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
  camera: THREE.Camera,
  glowStrength: () => number,
): StagePostFx {
  const size = renderer.getSize(new THREE.Vector2())
  const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 })
  const composer = new EffectComposer(renderer, target)
  const bloom = new UnrealBloomPass(size, glowStrength(), 0.45, 1.8)
  const output = new OutputPass()
  composer.addPass(new RenderPass(scene, camera))
  composer.addPass(bloom)
  composer.addPass(output)
  composer.setPixelRatio(renderer.getPixelRatio())
  composer.setSize(size.x, size.y)

  return {
    render: () => {
      bloom.strength = glowStrength()
      composer.render()
    },
    setSize: (width, height, pixelRatio) => {
      composer.setPixelRatio(pixelRatio)
      composer.setSize(width, height)
    },
    dispose: () => {
      bloom.dispose()
      output.dispose()
      composer.dispose()
    },
  }
}
