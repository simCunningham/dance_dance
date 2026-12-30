// Gives every person the camera sees a lasting identity, from how they look and not where they
// stand. The game server describes each person as a "look" (backend/dance/reid.py): 512 numbers
// covering clothes, hair and build, which stay similar for the same person from any angle or
// place. Everyone gets a gallery of their looks. In every frame all detections are compared with
// all galleries and matched together, so two people can never be the same identity at once.
//
// Following a person from one frame to the next only smooths out single odd frames, and shows
// which new looks (bending down, turning away) belong to a person already known. It never
// outvotes a clear difference in looks, so an identity cannot stay on the wrong person.
//
// No browser dependencies: the replay test bench (tools/replay.ts) runs this same code.
import type { Pose } from './api'

export type Box = [number, number, number, number]
export type Detection = { pose: Pose; box: Box; look: string }
export type Saved = { id: number; looks: string[] }

type Look = Float32Array
type Person = { id: number; gallery: { look: Look; raw: string }[]; frames: number }
type Track = { id: number; sure: boolean; box: Box; look: Look; seen: number; scores: Map<number, number>; clear: { look: Look; raw: string }[] }

// How alike a track must be to someone's gallery to be recognised as them. On recordings the
// same person scores about 0.85 and different people about 0.6.
const SAME = 0.69
// Someone followed without a break may look this different (an unusual pose) and stay themselves.
// Someone partly hidden may too: the picture of them is mostly of whoever is in front, so they
// are matched to whichever missing person fits best, until they are clear enough to be sure.
const STAY = 0.5
// Being followed from the last frame counts this much, enough only to break near ties.
const FOLLOWED = 0.04
// Clear frames in which a person matches nobody known before they get a new identity.
const CONFIRM = 10
const GALLERY = 32
// Two frames in a row less alike than this are not the same person, wherever they stand.
const ALIKE = 0.65
const LINK = 1000 // ms a track survives without a detection
const CROWDED = 0.15 // share of the smaller box covered by someone else
const COVERED = 0.35 // share of someone's box covered by others before a picture of the one in front is mixed too
const BLENDED = 0.8 // pictures this alike of two overlapping people are mostly of the same one
const SWITCHED = 0.08 // how much better someone else must fit before a figure's history is dropped
const SMOOTH = 0.6
const REMEMBER = 12 // most people saved

const area = (b: Box) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1])
const shared = (a: Box, b: Box) => area([Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.min(a[2], b[2]), Math.min(a[3], b[3])])
// Feet lower in the picture are nearer the camera; when level, the bigger box is.
const behind = (d: Detection, o: Detection) => (Math.abs(d.box[3] - o.box[3]) > 0.02 ? d.box[3] < o.box[3] : area(d.box) < area(o.box))
const iou = (a: Box, b: Box) => shared(a, b) / (area(a) + area(b) - shared(a, b) || 1)

function decode(raw: string): Look {
  const look = Float32Array.from(atob(raw), c => (c.charCodeAt(0) << 24) >> 24)
  const size = Math.hypot(...look) || 1
  return look.map(v => v / size)
}

function alike(a: Look, b: Look) {
  let sum = 0
  for (let k = 0; k < a.length; k++) sum += a[k] * b[k]
  return sum
}

// Likeness to a person: the average of the three most similar looks in their gallery.
function score(person: Person, look: Look) {
  const best = person.gallery.map(g => alike(g.look, look)).sort((a, b) => b - a).slice(0, 3)
  return best.reduce((a, b) => a + b, 0) / best.length
}

// Keeps a gallery varied: near copies are skipped, and when full the most repeated look goes.
function remember(person: Person, look: Look, raw: string) {
  const { gallery } = person
  if (gallery.some(g => alike(g.look, look) > 0.93)) return
  gallery.push({ look, raw })
  if (gallery.length <= GALLERY) return
  let most = -1
  let drop = 0
  for (let i = 0; i < gallery.length; i++)
    for (let j = 0; j < i; j++) {
      const a = alike(gallery[i].look, gallery[j].look)
      if (a > most) [most, drop] = [a, j]
    }
  gallery.splice(drop, 1)
}

// The best way to give rows different columns, where gain <= 0 means "not possible".
function match(gain: number[][]) {
  const best = { total: -1, pick: [] as number[] }
  const top = gain.map(row => Math.max(0, ...row))
  const left = gain.map((_, i) => top.slice(i).reduce((a, b) => a + b, 0)).concat(0)
  const pick: number[] = []
  const used = new Set<number>()
  const walk = (i: number, total: number) => {
    if (total + left[i] <= best.total) return
    if (i === gain.length) return void Object.assign(best, { total, pick: [...pick] })
    const options = gain[i].map((g, j) => ({ g, j })).filter(o => o.g > 0 && !used.has(o.j)).sort((a, b) => b.g - a.g)
    for (const { g, j } of options) {
      used.add(j)
      pick[i] = j
      walk(i + 1, total + g)
      used.delete(j)
    }
    pick[i] = -1
    walk(i + 1, total)
  }
  walk(0, 0)
  return best.pick
}

export class Identities {
  private people: Person[] = []
  private tracks: Track[] = []
  private next = 1

  constructor(saved: Saved[] = []) {
    this.people = saved.map(p => ({ id: p.id, gallery: p.looks.map(raw => ({ raw, look: decode(raw) })), frames: 1000 }))
    this.next = Math.max(0, ...saved.map(p => p.id)) + 1
  }

  // Everyone seen for more than a moment, keeping the given ids whatever happens.
  save(keep: number[] = []): Saved[] {
    const kept = this.people.filter(p => keep.includes(p.id))
    const others = this.people.filter(p => !keep.includes(p.id) && p.frames > 30).slice(-Math.max(0, REMEMBER - kept.length))
    return [...kept, ...others].map(p => ({ id: p.id, looks: p.gallery.map(g => g.raw) }))
  }

  // The identity of each detection, or 0 while someone new is still being looked at.
  update(found: Detection[], now: number): number[] {
    const looks = found.map(d => decode(d.look))
    const overlaps = (d: Detection, o: Detection) => d !== o && shared(d.box, o.box) > CROWDED * Math.min(area(d.box), area(o.box))
    // Whoever stands behind is partly covered, so their picture shows someone else too. So does the one in front's, if they overlap a lot.
    const crowded = found.map(d => found.some(o => overlaps(d, o) && (behind(d, o) || shared(d.box, o.box) > COVERED * area(d.box))))
    // A picture that looks just like the person in front is mostly of them, and says little about who is behind.
    const blended = found.map((d, i) => found.some((o, k) => overlaps(d, o) && behind(d, o) && alike(looks[i], looks[k]) > BLENDED))

    const old = this.tracks.filter(t => now - t.seen < LINK)
    const links = match(found.map((d, i) => old.map(t => {
      const same = alike(looks[i], t.look) - ALIKE
      return same > 0 ? iou(d.box, t.box) - 0.3 + same * 3 : 0
    })))
    const tracks = found.map((d, i): Track => {
      const before = links[i] >= 0 ? old[links[i]] : undefined
      return before ? Object.assign(before, { box: d.box, look: looks[i], seen: now }) : { id: 0, sure: false, box: d.box, look: looks[i], seen: now, scores: new Map(), clear: [] }
    })
    this.tracks = [...tracks, ...old.filter(t => !tracks.includes(t))]

    tracks.forEach((t, i) => {
      // Clearly someone else now: forget the old scores at once instead of fading them out.
      const raw = this.people.map(p => score(p, looks[i]))
      const own = this.people.findIndex(p => p.id === t.id)
      if (own >= 0 && Math.max(...raw) - raw[own] > SWITCHED) t.scores.clear()
      this.people.forEach((p, k) => {
        const before = t.scores.get(p.id) ?? raw[k]
        t.scores.set(p.id, before + (raw[k] - before) * SMOOTH)
      })
    })

    const people = this.people
    const gain = (t: Track, p: Person, hidden: boolean) => {
      const s = t.scores.get(p.id)!
      const follows = t.id === p.id
      return s > (hidden || (follows && t.sure) ? STAY : SAME) ? s - STAY + 0.05 + (follows ? FOLLOWED : 0) : 0
    }
    const picks = match(tracks.map((t, i) => people.map(p => gain(t, p, crowded[i]) * (blended[i] ? 0.3 : 1))))
    tracks.forEach((t, i) => {
      const id = picks[i] >= 0 ? people[picks[i]].id : 0
      t.sure = id > 0 && (!crowded[i] || (t.sure && t.id === id))
      t.id = id
      if (crowded[i]) return
      if (!t.id) {
        // Someone bent over at the edge of the shot is no basis for a new identity: wait for a face.
        if (found[i].pose[0][2] < 0.5) return
        t.clear.push({ look: looks[i], raw: found[i].look })
        if (t.clear.length < CONFIRM) return
        const person: Person = { id: this.next++, gallery: [], frames: 0 }
        for (const c of t.clear) remember(person, c.look, c.raw)
        this.people = [...this.people, person]
        t.id = person.id
        t.sure = true
      }
      t.clear = []
      const person = this.people.find(p => p.id === t.id)!
      person.frames++
      // Learn this look, unless it is more like someone else.
      const own = score(person, looks[i])
      if (this.people.every(p => p === person || score(p, looks[i]) < own - 0.05)) remember(person, looks[i], found[i].look)
    })
    return tracks.map(t => t.id)
  }
}
