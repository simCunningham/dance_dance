import { PoseLandmarker } from '@mediapipe/tasks-vision'
import wasmLoaderPath from '@mediapipe/tasks-vision/vision_wasm_internal.js?url'
import wasmBinaryPath from '@mediapipe/tasks-vision/vision_wasm_internal.wasm?url'
import type { Point, Pose } from './api'

const JOINTS = [0, 12, 11, 14, 13, 16, 15, 24, 23, 26, 25, 28, 27]

let camera: Promise<HTMLVideoElement> | undefined
let tracker: Promise<PoseLandmarker> | undefined

const create = (delegate: 'GPU' | 'CPU') =>
  PoseLandmarker.createFromOptions({ wasmLoaderPath, wasmBinaryPath }, { baseOptions: { modelAssetPath: '/api/model', delegate }, runningMode: 'VIDEO', numPoses: 4 })

export const getTracker = () => (tracker ??= create('GPU').catch(() => create('CPU')))

export const getCamera = () =>
  (camera ??= navigator.mediaDevices
    .getUserMedia({ video: { width: 960, height: 540, frameRate: { ideal: 30, max: 30 }, facingMode: 'user' } })
    .then(async stream => {
      const video = Object.assign(document.createElement('video'), { srcObject: stream, muted: true, playsInline: true, disableRemotePlayback: true })
      await video.play()
      return video
    })
    .catch(error => {
      camera = undefined
      throw error
    }))

const centre = (pose: Pose) => (pose[1][0] + pose[2][0] + pose[7][0] + pose[8][0]) / 4

export const fullBody = (pose: Pose | null) => !!pose && [1, 2, 7, 8, 11, 12].every(i => pose[i][2] > 0.5)

type Look = { top: number[]; legs?: number[] }
type Slot = { x: number; seen: number; look?: Look; n: number }

// Players keep their slot (and so their member) by where they stand and by what they wear.
// Position alone swaps people whenever they cross or one of them drops out of detection for a
// moment, so each slot also learns the colours of its player's top and legs and matching leans
// on those whenever they are known.
const SAMPLE_W = 96
const SAMPLE_H = 54
const EMPTY = 2.5
let sampler: CanvasRenderingContext2D | undefined
let state: { players: number; slots: Slot[] } | undefined

function frame(video: HTMLVideoElement) {
  sampler ??= Object.assign(document.createElement('canvas'), { width: SAMPLE_W, height: SAMPLE_H }).getContext('2d', { willReadFrequently: true })!
  sampler.drawImage(video, 0, 0, SAMPLE_W, SAMPLE_H)
  return sampler.getImageData(0, 0, SAMPLE_W, SAMPLE_H).data
}

const lerp = (a: Point, b: Point, t: number) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]

function mean(img: Uint8ClampedArray, points: number[][]) {
  const sum = [0, 0, 0]
  for (const [x, y] of points) {
    // Pose x is mirrored for display, the raw video is not.
    const px = Math.min(SAMPLE_W - 1, Math.max(0, Math.round((1 - x) * SAMPLE_W)))
    const py = Math.min(SAMPLE_H - 1, Math.max(0, Math.round(y * SAMPLE_H)))
    const k = (py * SAMPLE_W + px) * 4
    for (let c = 0; c < 3; c++) sum[c] += img[k + c] / 255
  }
  return sum.map(v => v / points.length)
}

function lookOf(pose: Pose, img: Uint8ClampedArray): Look | undefined {
  if (![1, 2, 7, 8].every(i => pose[i][2] > 0.5)) return
  const top: number[][] = []
  for (const u of [0.3, 0.5, 0.7])
    for (const v of [0.25, 0.5, 0.75]) {
      const a = lerp(pose[1], pose[2], u)
      const b = lerp(pose[7], pose[8], u)
      top.push([a[0] + (b[0] - a[0]) * v, a[1] + (b[1] - a[1]) * v])
    }
  const legs: number[][] = []
  for (const [hip, knee] of [[7, 9], [8, 10]])
    if (pose[knee][2] > 0.5) for (const t of [0.3, 0.5, 0.7]) legs.push(lerp(pose[hip], pose[knee], t))
  return { top: mean(img, top), legs: legs.length ? mean(img, legs) : undefined }
}

const gap = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])

function lookGap(a: Look, b: Look) {
  const top = gap(a.top, b.top)
  return a.legs && b.legs ? (top + gap(a.legs, b.legs)) / 2 : top
}

function blend(slot: Slot, look: Look) {
  const k = Math.max(0.03, 1 / (slot.n + 1))
  const mix = (old: number[] | undefined, now: number[] | undefined) => (old && now ? old.map((v, c) => v + (now[c] - v) * k) : (now ?? old))
  slot.look = slot.look ? { top: mix(slot.look.top, look.top)!, legs: mix(slot.look.legs, look.legs) } : look
  slot.n++
}

function cost(slot: Slot, x: number, look: Look | undefined, now: number) {
  // The longer a slot has gone unseen, the further its player may have moved.
  const away = Math.min(now - slot.seen, 3000) / 1000
  let c = Math.abs(x - slot.x) / (0.12 + 0.4 * away)
  // Capped so clothes decide between people but an arm across the chest never drops a player.
  if (look && slot.look && slot.n >= 5) c += Math.min(lookGap(look, slot.look) / 0.08, 1.5)
  return c
}

// Tries every way to give each slot one detection (or none) and keeps the cheapest.
function assign(costs: number[][], slots: number, found: number) {
  let best = { total: Infinity, pick: [] as number[] }
  const pick: number[] = []
  const used = new Set<number>()
  const walk = (j: number, total: number) => {
    if (total >= best.total) return
    if (j === slots) return void (best = { total, pick: [...pick] })
    pick[j] = -1
    walk(j + 1, total + EMPTY)
    for (let i = 0; i < found; i++) {
      if (used.has(i) || costs[i][j] >= EMPTY * 2) continue
      used.add(i)
      pick[j] = i
      walk(j + 1, total + costs[i][j])
      used.delete(i)
    }
  }
  walk(0, 0)
  return best.pick
}

export function track(landmarker: PoseLandmarker, video: HTMLVideoElement, players: number) {
  const now = performance.now()
  if (state?.players !== players)
    state = { players, slots: Array.from({ length: players }, (_, i) => ({ x: (i + 0.5) / players, seen: -Infinity, n: 0 })) }
  const { slots } = state
  const found = landmarker.detectForVideo(video, now).landmarks.map(l => JOINTS.map(j => [1 - l[j].x, l[j].y, l[j].visibility ?? 0] as Point))
  if (!found.length) return slots.map(() => null)
  const img = frame(video)
  const xs = found.map(centre)
  const looks = found.map(pose => lookOf(pose, img))
  const costs = found.map((_, i) => slots.map(slot => cost(slot, xs[i], looks[i], now)))
  const pick = assign(costs, slots.length, found.length)
  return slots.map((slot, j) => {
    const i = pick[j]
    if (i < 0) return null
    slot.x = xs[i]
    slot.seen = now
    // Only learn colours when this player stands clear of everyone else, so a crossing never
    // teaches one slot the other player's clothes.
    const clear = xs.every((x, k) => k === i || Math.abs(x - xs[i]) > 0.15)
    const look = looks[i]
    if (look && clear && costs[i][j] < 1.5) blend(slot, look)
    return found[i]
  })
}
