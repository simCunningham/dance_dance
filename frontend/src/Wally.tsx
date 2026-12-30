import { useEffect, useRef, type RefObject } from 'react'
import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'

// Wally the dog dances beside the camera on Fancy. The beat grid was measured from the song's audio.
const BPM = 132
const FIRST_BEAT = 0.338
const BEAT = 60 / BPM
// One tail wag in the model's idle_wag clip lasts 0.9375 s; stretch it to two beats of the song
const WAG = 0.9375 / (2 * BEAT)

type Props = { video: RefObject<HTMLVideoElement | null> }

type Rest = { obj: THREE.Object3D; position: THREE.Vector3; quaternion: THREE.Quaternion }

const ease = (x: number) => 0.5 - 0.5 * Math.cos(Math.PI * Math.min(1, Math.max(0, x)))

export default function Wally({ video }: Props) {
  const box = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = box.current
    if (!el) return
    let gone = false
    const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true })
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio))
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    el.appendChild(renderer.domElement)

    const scene = new THREE.Scene()
    scene.add(new THREE.HemisphereLight(0xfff4e0, 0x2a2a66, 1.6))
    const sun = new THREE.DirectionalLight(0xffffff, 2.4)
    sun.position.set(3, 6, 5)
    scene.add(sun)
    const rim = new THREE.DirectionalLight(0xff7ac8, 1.4)
    rim.position.set(-4, 3, -4)
    scene.add(rim)

    const camera = new THREE.PerspectiveCamera(28, 1, 0.1, 100)
    camera.position.set(1.2, 1.7, 6.2)
    camera.lookAt(0.3, 1.0, 0)

    // A soft shadow under him so he stands on something
    const shadow = new THREE.Mesh(
      new THREE.CircleGeometry(1.6, 48),
      new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.35, depthWrite: false }),
    )
    shadow.rotation.x = -Math.PI / 2
    shadow.scale.set(1.1, 0.55, 1)
    shadow.position.y = 0.01
    scene.add(shadow)

    const stage = new THREE.Group()
    scene.add(stage)

    let mixer: THREE.AnimationMixer | null = null
    let wag: THREE.AnimationAction | null = null
    const bones: Record<string, THREE.Object3D> = {}
    const rest: Rest[] = []

    const loader = new GLTFLoader()
    loader.load('/wally.glb', gltf => {
      if (gone) return
      const dog = gltf.scene
      // The model faces +X; turn him three-quarters toward the viewer and the camera preview on his right
      dog.rotation.y = -0.55
      stage.add(dog)
      dog.traverse(o => {
        if (o.name) bones[o.name] = o
      })
      for (const name of ['root', 'hip', 'chest', 'neck', 'head', 'fuL', 'flL', 'fuR', 'flR', 't0']) {
        const obj = bones[name]
        if (obj) rest.push({ obj, position: obj.position.clone(), quaternion: obj.quaternion.clone() })
      }
      mixer = new THREE.AnimationMixer(dog)
      const clip = gltf.animations.find(a => a.name === 'idle_wag')
      if (clip) {
        wag = mixer.clipAction(clip)
        wag.play()
      }
    })
    loader.load('/banana.glb', gltf => {
      if (gone) return
      const banana = gltf.scene
      banana.scale.setScalar(0.9)
      banana.position.set(1.05, 0.05, 0.8)
      banana.rotation.y = 0.8
      scene.add(banana)
    })

    const resize = () => {
      const w = el.clientWidth
      const h = el.clientHeight
      if (!w || !h) return
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
    }
    const watcher = new ResizeObserver(resize)
    watcher.observe(el)
    resize()

    const turn = new THREE.Quaternion()
    const spin = (obj: THREE.Object3D | undefined, x: number, y: number, z: number) => {
      if (!obj) return
      turn.setFromEuler(new THREE.Euler(x, y, z))
      obj.quaternion.multiply(turn)
    }

    let idle = 0
    let last = performance.now()
    let frame = 0
    const draw = (stamp: number) => {
      frame = requestAnimationFrame(draw)
      const dt = Math.min(0.1, (stamp - last) / 1000)
      last = stamp
      const v = video.current
      const dancing = !!v && !v.paused && !v.ended
      const t = v?.currentTime ?? 0
      if (!mixer) return renderer.render(scene, camera)

      for (const r of rest) {
        r.obj.position.copy(r.position)
        r.obj.quaternion.copy(r.quaternion)
      }

      // Lock the tail wag to the music while it plays; wag freely when paused
      idle += dt
      if (wag) wag.time = ((dancing ? (t - FIRST_BEAT) * WAG : idle) % wag.getClip().duration + wag.getClip().duration) % wag.getClip().duration
      mixer.update(0)

      const b = (t - FIRST_BEAT) / BEAT
      const beat = ((b % 1) + 1) % 1
      const bar = Math.floor(b / 4)
      const inBar = ((b % 4) + 4) % 4
      const amp = dancing ? 1 : 0

      // Bounce: land on every beat
      const hop = Math.sin(Math.PI * beat) * amp
      const root = bones.root
      if (root) root.position.y += 0.16 * hop

      // Sway side to side every two beats, like in the music video
      const sway = Math.sin((Math.PI * b) / 2) * amp
      stage.rotation.y = 0.42 * sway
      stage.position.x = 0.18 * sway

      // Every fourth bar, spin all the way round over the last two beats
      if (dancing && bar % 4 === 3 && inBar >= 2) stage.rotation.y += Math.PI * 2 * ease((inBar - 2) / 2)

      // Paw up on alternate beats: left paw on even beats, right on odd
      const left = Math.floor(b) % 2 === 0
      const lift = Math.sin(Math.PI * beat) * amp
      spin(bones[left ? 'fuL' : 'fuR'], 0, 0, 0.9 * lift)
      spin(bones[left ? 'flL' : 'flR'], 0, 0, -1.3 * lift)
      spin(bones.chest, (left ? 1 : -1) * 0.12 * lift, 0, 0.1 * lift)

      // Head bob on the beat and a little tilt with the sway
      spin(bones.head, 0.18 * sway, 0, -0.16 * Math.sin(2 * Math.PI * beat) * amp)
      spin(bones.hip, 0, 0, -0.06 * hop)

      shadow.scale.set(1.1 - 0.12 * hop, 0.55 - 0.06 * hop, 1)
      shadow.position.x = stage.position.x
      renderer.render(scene, camera)
    }
    frame = requestAnimationFrame(draw)

    return () => {
      gone = true
      cancelAnimationFrame(frame)
      watcher.disconnect()
      renderer.dispose()
      renderer.domElement.remove()
    }
  }, [video])

  return <div ref={box} className="wally" role="img" aria-label="Wally the dog dancing" />
}
