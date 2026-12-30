import { PoseLandmarker } from '@mediapipe/tasks-vision'
import wasmLoaderPath from '@mediapipe/tasks-vision/vision_wasm_internal.js?url'
import wasmBinaryPath from '@mediapipe/tasks-vision/vision_wasm_internal.wasm?url'
import type { Point, Pose } from './api'
import { note } from './record'

// Same order as the song's moves: 13 scored joints, then pinky, index finger and thumb per hand, then the ears.
const JOINTS = [0, 12, 11, 14, 13, 16, 15, 24, 23, 26, 25, 28, 27, 18, 17, 20, 19, 22, 21, 8, 7]

let camera: Promise<HTMLVideoElement> | undefined
let tracker: Promise<PoseLandmarker> | undefined

const create = (delegate: 'GPU' | 'CPU') =>
  // minTrackingConfidence 1 makes the model look for people afresh in every frame. Its usual
  // shortcut follows each skeleton from the previous frame, and when two people cross both
  // skeletons can latch onto the same person, leaving the other one undetected for seconds.
  PoseLandmarker.createFromOptions(
    { wasmLoaderPath, wasmBinaryPath },
    { baseOptions: { modelAssetPath: '/api/model', delegate }, runningMode: 'VIDEO', numPoses: 4, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 1 },
  )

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

type Look = { top: number[]; legs?: number[]; head?: number[] }
type Slot = { x: number; v: number; seen: number; look?: Look; n: number }

// Players keep their slot (and so their member) by where they stand and by what they wear.
// Position alone swaps people whenever they cross or one of them drops out of detection for a
// moment, so each slot also learns the colours of its player's top and legs and matching leans
// on those whenever they are known.
const SAMPLE_W = 192
const SAMPLE_H = 108
const EMPTY = 2.5
const LEARNED = 15
// How much better (in summed colour distance) another assignment must fit, frame after frame,
// before the tracker decides two players were swapped and hands them back.
const SWAP_MARGIN = 0.08
const SWAP_FRAMES = 4
let sampler: CanvasRenderingContext2D | undefined
let state: { players: number; slots: Slot[]; doubt: number; locked: boolean[]; raise: { x: number; frames: number } | null } | undefined
// Frames a raised hand must be held (about two thirds of a second) to claim a player number.
const HOLD = 20

// Hand above the head.
const raised = (pose: Pose) => pose[0][2] > 0.5 && [5, 6].some(w => pose[w][2] > 0.5 && pose[w][1] < pose[0][1])

// Which player number is waiting to be claimed (-1 when everyone is locked in), and how far
// through holding a hand up the claimer is, from 0 to 1.
// Forget who claimed which player number, to lock in again.
export const resetLocks = () => {
  if (!state) return
  state.locked.fill(false)
  state.raise = null
}

export const lockStatus = () => ({ next: state ? state.locked.indexOf(false) : 0, hold: state?.raise ? Math.min(1, state.raise.frames / HOLD) : 0 })

function frame(video: HTMLVideoElement) {
  sampler ??= Object.assign(document.createElement('canvas'), { width: SAMPLE_W, height: SAMPLE_H }).getContext('2d', { willReadFrequently: true })!
  sampler.drawImage(video, 0, 0, SAMPLE_W, SAMPLE_H)
  return sampler.getImageData(0, 0, SAMPLE_W, SAMPLE_H).data
}

const lerp = (a: Point, b: Point, t: number) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]

// Median colour of the sampled points, so an arm or hand passing in front barely moves it.
function median(img: Uint8ClampedArray, points: number[][]) {
  const channels: number[][] = [[], [], []]
  for (const [x, y] of points) {
    // Pose x is mirrored for display, the raw video is not.
    const px = Math.min(SAMPLE_W - 1, Math.max(0, Math.round((1 - x) * SAMPLE_W)))
    const py = Math.min(SAMPLE_H - 1, Math.max(0, Math.round(y * SAMPLE_H)))
    const k = (py * SAMPLE_W + px) * 4
    for (let c = 0; c < 3; c++) channels[c].push(img[k + c] / 255)
  }
  const [r, g, b] = channels.map(v => v.sort((a, b) => a - b)[v.length >> 1])
  // Brightness plus hue-like ratios: a camera adjusting its exposure shifts the first and
  // barely touches the others, so the same shirt keeps matching itself.
  const sum = r + g + b + 0.15
  return [(r + g + b) / 3, (1.5 * r) / sum, (1.5 * g) / sum]
}

function lookOf(pose: Pose, img: Uint8ClampedArray): Look | undefined {
  if (![1, 2, 7, 8].every(i => pose[i][2] > 0.5)) return
  const top: number[][] = []
  for (const u of [0.25, 0.375, 0.5, 0.625, 0.75])
    for (const v of [0.2, 0.35, 0.5, 0.65, 0.8]) {
      const a = lerp(pose[1], pose[2], u)
      const b = lerp(pose[7], pose[8], u)
      top.push([a[0] + (b[0] - a[0]) * v, a[1] + (b[1] - a[1]) * v])
    }
  const legs: number[][] = []
  for (const [hip, knee] of [[7, 9], [8, 10]])
    if (pose[knee][2] > 0.5) for (const t of [0.2, 0.35, 0.5, 0.65, 0.8]) legs.push(lerp(pose[hip], pose[knee], t))
  // Hair and head: around the nose and ears and a little above, which tells people apart even
  // when they wear the same outfit.
  const head: number[][] = []
  const ears = [19, 20].filter(j => pose[j]?.[2] > 0.5)
  if (pose[0][2] > 0.5 && ears.length) {
    const size = Math.max(...ears.map(j => Math.hypot(pose[j][0] - pose[0][0], pose[j][1] - pose[0][1])), 0.01)
    for (const j of [0, ...ears]) for (const [dx, dy] of [[0, -1.2], [0, -0.7], [-0.4, -0.9], [0.4, -0.9]]) head.push([pose[j][0] + dx * size, pose[j][1] + dy * size])
  }
  return { top: median(img, top), legs: legs.length ? median(img, legs) : undefined, head: head.length ? median(img, head) : undefined }
}

const gap = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])

function lookGap(a: Look, b: Look) {
  const parts = [gap(a.top, b.top)]
  if (a.legs && b.legs) parts.push(gap(a.legs, b.legs))
  if (a.head && b.head) parts.push(gap(a.head, b.head))
  return parts.reduce((x, y) => x + y) / parts.length
}

function blend(slot: Slot, look: Look) {
  const k = Math.max(0.03, 1 / (slot.n + 1))
  const mix = (old: number[] | undefined, now: number[] | undefined) => (old && now ? old.map((v, c) => v + (now[c] - v) * k) : (now ?? old))
  slot.look = slot.look ? { top: mix(slot.look.top, look.top)!, legs: mix(slot.look.legs, look.legs), head: mix(slot.look.head, look.head) } : look
  slot.n++
}

// Where a slot's player should be now, carrying on in the direction they were moving so two
// people walking past each other keep going instead of bouncing back onto each other's slot.
const predict = (slot: Slot, now: number) => slot.x + slot.v * Math.min(now - slot.seen, 300)

function cost(slot: Slot, x: number, look: Look | undefined, now: number) {
  // The longer a slot has gone unseen, the further its player may have moved.
  const away = Math.min(now - slot.seen, 3000) / 1000
  let c = Math.abs(x - predict(slot, now)) / (0.12 + 0.4 * away)
  // Capped so clothes decide between people but an arm across the chest never drops a player.
  if (look && slot.look && slot.n >= LEARNED) c += Math.min(lookGap(look, slot.look) / 0.08, 1.5)
  return c
}

// The model sometimes returns two skeletons on one person (most often right after a crossing).
// Keep only one, or the second would be handed to the other player's slot.
function distinct(found: Pose[]) {
  const keep: Pose[] = []
  const torso = (p: Pose) => [1, 2, 7, 8].map(i => p[i])
  const strength = (p: Pose) => torso(p).reduce((sum, q) => sum + q[2], 0)
  for (const pose of [...found].sort((a, b) => strength(b) - strength(a))) {
    const size = Math.hypot(pose[1][0] - pose[7][0], pose[1][1] - pose[7][1]) || 0.1
    const same = keep.some(k => torso(k).every((q, n) => Math.hypot(q[0] - torso(pose)[n][0], q[1] - torso(pose)[n][1]) < 0.35 * size))
    if (!same) keep.push(pose)
  }
  return keep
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

export function track(landmarker: PoseLandmarker, video: HTMLVideoElement, players: number, claiming = false) {
  const now = performance.now()
  if (state?.players !== players)
    state = { players, doubt: 0, locked: Array(players).fill(false), raise: null, slots: Array.from({ length: players }, (_, i) => ({ x: (i + 0.5) / players, v: 0, seen: -Infinity, n: 0 })) }
  const { slots } = state
  const found = distinct(landmarker.detectForVideo(video, now).landmarks.map(l => JOINTS.map(j => [1 - l[j].x, l[j].y, l[j].visibility ?? 0] as Point)))
  record(now, found)
  if (!found.length) {
    note('frame', { found: [], pick: slots.map(() => -1), locked: [...state.locked], claiming })
    return slots.map(() => null)
  }
  const img = frame(video)
  const xs = found.map(centre)
  const looks = found.map(pose => lookOf(pose, img))
  const clear = xs.map((x, i) => xs.every((y, k) => k === i || Math.abs(x - y) > 0.15))
  // A locked-in player wins a tie with a slot nobody has claimed.
  const costs = found.map((_, i) => slots.map((slot, j) => cost(slot, xs[i], looks[i], now) + (state!.locked[j] ? 0 : 0.05)))
  let pick = assign(costs, slots.length, found.length)

  // Position can be fooled for good when people cross: once the wrong person is on a slot,
  // following them frame by frame looks perfectly smooth. So whenever everyone is standing
  // apart again, check the pick against clothes alone, and if clothes clearly say the players
  // are on each other's slots (or a bystander took one) for a few frames running, swap back.
  const gaps = found.map((_, i) => slots.map(slot => (looks[i] && clear[i] && slot.look && slot.n >= LEARNED ? lookGap(looks[i]!, slot.look) : null)))
  const byLook = assign(gaps.map((row, i) => row.map((g, j) => (g === null ? costs[i][j] + 10 : g / 0.08))), slots.length, found.length)
  const fit = (p: number[]) => {
    let total = 0
    for (let j = 0; j < slots.length; j++) {
      if (p[j] === byLook[j] && p[j] === pick[j]) continue
      const g = p[j] < 0 ? null : gaps[p[j]][j]
      if (g === null) return null
      total += g
    }
    return total
  }
  const pickFit = fit(pick)
  const lookFit = fit(byLook)
  const differs = byLook.some((i, j) => i !== pick[j])
  if (differs && pickFit !== null && lookFit !== null && pickFit - lookFit > SWAP_MARGIN) {
    if (++state.doubt >= SWAP_FRAMES) {
      pick = byLook
      state.doubt = 0
      slots.forEach((slot, j) => byLook[j] >= 0 && (slot.v = 0))
    }
  } else state.doubt = 0

  // Lock-in: in the lobby each player in turn holds a hand up to claim their player number.
  // That person goes on the slot whatever the tracker thought, and their look is learned
  // fresh from them, so from then on the slot follows that person.
  const fresh = new Set<number>()
  const next = state.locked.indexOf(false)
  if (claiming && next >= 0) {
    const hands = found.map((_, i) => i).filter(i => raised(found[i]) && !state!.locked.some((l, k) => l && pick[k] === i))
    if (hands.length === 1) {
      const i = hands[0]
      state.raise = state.raise && Math.abs(state.raise.x - xs[i]) < 0.1 ? { x: xs[i], frames: state.raise.frames + 1 } : { x: xs[i], frames: 1 }
      if (state.raise.frames >= HOLD) {
        // Whichever slot had this person gives them up, forgets their clothes and looks for its
        // own player afresh.
        pick.forEach((p, k) => {
          if (p === i && k !== next) Object.assign(slots[k], { seen: -Infinity, v: 0, look: undefined, n: 0 })
        })
        pick = pick.map(p => (p === i ? -1 : p))
        pick[next] = i
        Object.assign(slots[next], { look: undefined, n: 0, v: 0 })
        state.locked[next] = true
        state.raise = null
        fresh.add(next)
      }
    } else state.raise = null
  }

  note('frame', { found: found.map(p => p.map(q => q.map(v => Math.round(v * 1000) / 1000))), pick, locked: [...state.locked], claiming })
  if (fresh.size) note('lock', { slot: [...fresh][0], x: xs[pick[[...fresh][0]]] })

  return slots.map((slot, j) => {
    const i = pick[j]
    if (i < 0) return null
    const dt = now - slot.seen
    if (dt > 0 && dt < 300) slot.v += ((xs[i] - slot.x) / dt - slot.v) * 0.3
    else slot.v = 0
    slot.x = xs[i]
    slot.seen = now
    // Only learn colours when this player stands clear of everyone else and still looks like
    // themselves, so neither a crossing nor a swap teaches a slot someone else's clothes.
    const look = looks[i]
    // Right after a lock-in the player is the one with a hand up, so learn them even if close to others.
    const claimed = state!.locked[j] && slot.n < LEARNED && (fresh.has(j) || raised(found[i]))
    if (look && (clear[i] || claimed) && (slot.n < LEARNED || lookGap(look, slot.look!) < 0.1)) blend(slot, look)
    return found[i]
  })
}

// Add ?log to the address to keep the last 90 seconds of what the camera saw, and press L to
// save it as a file, so a mix-up can be replayed and fixed exactly.
const LOG = typeof location !== 'undefined' && new URLSearchParams(location.search).has('log')
const log: { t: number; found: Pose[]; players: number }[] = []

function record(t: number, found: Pose[]) {
  if (!LOG) return
  log.push({ t, found: found.map(p => p.map(q => q.map(v => Math.round(v * 1000) / 1000) as Point)), players: state?.players ?? 0 })
  while (log.length && log[0].t < t - 90000) log.shift()
}

if (LOG)
  addEventListener('keydown', e => {
    if (e.key !== 'l' && e.key !== 'L') return
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob([JSON.stringify(log)])), download: `tracking-${Date.now()}.json` })
    a.click()
  })
