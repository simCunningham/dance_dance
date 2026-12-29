import type { Moves, Pose } from './api'

const LIMBS = [[1, 3, 2], [3, 5, 2], [2, 4, 2], [4, 6, 2], [7, 9, 1], [9, 11, 1], [8, 10, 1], [10, 12, 1]]

export const RATINGS = [
  { name: 'Perfect', min: 0.75, points: 100, color: '#6be675' },
  { name: 'Good', min: 0.6, points: 60, color: '#35d0ff' },
  { name: 'OK', min: 0.45, points: 30, color: '#ffd23f' },
  { name: 'Miss', min: 0, points: 0, color: '#ff5a5a' },
]

export type Tally = { score: number; combo: number; best: number; last: number; marks: number[] }

export const newTally = (): Tally => ({ score: 0, combo: 0, best: 0, last: -1, marks: [] })

export function frameAt(times: number[], t: number) {
  let lo = 0
  let hi = times.length - 1
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1
    if (times[mid] <= t) lo = mid
    else hi = mid - 1
  }
  return lo
}

export function similarity(target: Pose, player: Pose, targetAspect: number, playerAspect: number, min: number) {
  let sum = 0
  let total = 0
  for (const [a, b, weight] of LIMBS) {
    if (target[a][2] < min || target[b][2] < min) continue
    total += weight
    if (player[a][2] < 0.5 || player[b][2] < 0.5) continue
    const tx = (target[b][0] - target[a][0]) * targetAspect
    const ty = target[b][1] - target[a][1]
    const px = (player[b][0] - player[a][0]) * playerAspect
    const py = player[b][1] - player[a][1]
    const cos = (tx * px + ty * py) / (Math.hypot(tx, ty) * Math.hypot(px, py) || 1)
    sum += weight * Math.max(0, 1 - Math.acos(Math.max(-1, Math.min(1, cos))) / (Math.PI / 2))
  }
  return total ? sum / total : null
}

export class Scorer {
  tally = newTally()
  private second = -1
  private sum = 0
  private count = 0

  constructor(private moves: Moves, readonly index: number) {}

  add(t: number, pose: Pose | null, aspect: number) {
    const second = Math.floor(t)
    if (second !== this.second) {
      this.close()
      this.second = second
    }
    const { t: times, e, d, aspect: targetAspect, min_visibility } = this.moves
    if (e[this.index][frameAt(times, t)]) return
    let best: number | null = null
    for (let i = frameAt(times, t - 0.4), end = frameAt(times, t + 0.1); i <= end; i += 2) {
      if (e[this.index][i]) continue
      const s = pose ? similarity(d[this.index][i], pose, targetAspect, aspect, min_visibility) : 0
      if (s !== null && (best === null || s > best)) best = s
    }
    if (best === null) return
    this.sum += best
    this.count++
  }

  close() {
    const { tally } = this
    if (this.second >= 0) {
      const mean = this.sum / this.count
      const rating = this.count < 5 ? -1 : RATINGS.findIndex(r => mean >= r.min)
      tally.marks[this.second] = rating
      if (rating >= 0) {
        tally.last = rating
        tally.combo = RATINGS[rating].points ? tally.combo + 1 : 0
        tally.best = Math.max(tally.best, tally.combo)
        tally.score += RATINGS[rating].points + (RATINGS[rating].points ? Math.min(tally.combo, 20) : 0)
      }
    }
    this.second = -1
    this.sum = this.count = 0
  }
}

const STEP = 0.05
export const DELAYS = Array.from({ length: 61 }, (_, i) => i * STEP)
const MOTION = 0.2
const WINDOW = 30
const MIN_SAMPLES = 150

type Sample = { index: number; t: number; angles: (number | null)[]; before: (number | null)[] }

const anglesOf = (pose: Pose, aspect: number, min: number) =>
  LIMBS.map(([a, b]) => (pose[a][2] < min || pose[b][2] < min ? null : Math.atan2(pose[b][1] - pose[a][1], (pose[b][0] - pose[a][0]) * aspect)))

const turn = (now: number | null, then: number | null) => (now === null || then === null ? null : Math.atan2(Math.sin(now - then), Math.cos(now - then)))

// Finds how far behind the video the players are dancing, which is mostly the delay of a TV the
// tab is cast to. Whole poses change slowly, so matching them gives a blurry answer; instead
// it matches how each limb is turning (the player's against the member's), which lines up
// sharply in time. It looks at the last 30 seconds, picks the best delay in 0.05s steps, and
// only moves the delay when the evidence holds up, so it settles instead of wobbling.
export class DelayFinder {
  private samples: Sample[] = []
  private history: { t: number; angles: (number | null)[] }[][] = []
  private current: number
  private pending: number | null = null
  private targets = new Map<number, ((number | null)[] | null)[]>()
  private checked = -Infinity
  private last: number | null = null

  constructor(private moves: Moves, start = 0) {
    this.current = start
  }

  add(index: number, t: number, pose: Pose | null, aspect: number) {
    if (!pose) return
    const angles = anglesOf(pose, aspect, 0.5)
    const past = (this.history[index] ??= [])
    past.push({ t, angles })
    while (past.length && past[0].t < t - MOTION - 0.1) past.shift()
    const then = past.find(p => p.t >= t - MOTION)
    if (!then || t - then.t < MOTION * 0.7) return
    this.samples.push({ index, t, angles, before: then.angles })
    while (this.samples.length && this.samples[0].t < t - WINDOW) this.samples.shift()
    if (this.samples.length && this.samples[0].t > t) this.samples = [] // video jumped back
  }

  // Follow a delay set by hand, so measuring picks up from there when it is switched back on.
  set(delay: number) {
    this.current = delay
    this.pending = null
  }

  private target(index: number, t: number) {
    const { t: times, e, d, aspect, min_visibility } = this.moves
    const i = frameAt(times, t)
    let cache = this.targets.get(index)
    if (!cache) this.targets.set(index, (cache = []))
    if (cache[i] === undefined) cache[i] = e[index][i] ? null : anglesOf(d[index][i], aspect, min_visibility)
    return cache[i]
  }

  private scores() {
    return DELAYS.map(delay => {
      let sum = 0
      let count = 0
      for (const { index, t, angles, before } of this.samples) {
        const now = this.target(index, t - delay)
        const then = this.target(index, t - delay - MOTION)
        if (!now || !then) continue
        let dot = 0
        let mine = 0
        let theirs = 0
        for (let k = 0; k < angles.length; k++) {
          const a = turn(angles[k], before[k])
          const b = turn(now[k], then[k])
          if (a === null || b === null) continue
          dot += a * b
          mine += a * a
          theirs += b * b
        }
        if (mine < 0.01 || theirs < 0.01) continue
        sum += dot / Math.sqrt(mine * theirs)
        count++
      }
      return count ? sum / count : null
    })
  }

  best() {
    const now = performance.now()
    if (now - this.checked < 2000) return this.last
    this.checked = now
    this.last = this.measure()
    return this.last
  }

  private measure() {
    if (this.samples.length < MIN_SAMPLES) return null
    const scores = this.scores()
    const valid = scores.filter((s): s is number => s !== null)
    if (valid.length < DELAYS.length / 2) return null
    const top = Math.max(...valid)
    const k = scores.indexOf(top)
    const mean = valid.reduce((a, b) => a + b) / valid.length
    if (top < 0.15 || top - mean < 0.08) return null
    // Refine between steps from the shape of the peak.
    const left = scores[k - 1] ?? top
    const right = scores[k + 1] ?? top
    const bend = left - 2 * top + right
    const found = DELAYS[k] + (bend < 0 ? (STEP * (left - right)) / (2 * bend) : 0)
    const near = Math.abs(found - this.current) < 0.15
    // Small corrections apply right away (smoothed); a big jump needs two readings that agree.
    if (near) this.current += (found - this.current) * 0.5
    else if (this.pending !== null && Math.abs(found - this.pending) < 0.15) {
      this.current = found
      this.pending = null
    } else this.pending = found
    return Math.round(this.current * 100) / 100
  }
}
