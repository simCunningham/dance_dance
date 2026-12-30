// Gives every person the camera sees a lasting identity, from how they look and not where they
// stand. The game server describes each person as a "look" (backend/dance/reid.py): 512 numbers
// covering clothes, hair and build, which stay similar for the same person from any angle or
// place. Everyone gets a gallery of their looks. People change clothes, so looks only count for one
// song. Only a "face" may tell who someone is from one song to the next, or after the page reloads.
// The server does not describe faces yet, so for now everyone starts anew each time. In every frame all detections are compared with
// all galleries and matched together, so two people can never be the same identity at once.
//
// Following a person from one frame to the next only smooths out single odd frames, and shows
// which new looks (bending down, turning away) belong to a person already known. It never
// outvotes a clear difference in looks, so an identity cannot stay on the wrong person.
//
// No browser dependencies: the replay test bench (tools/replay.ts) runs this same code.
import type { Pose } from './api'

export type Box = [number, number, number, number]
export type Detection = { pose: Pose; box: Box; look: string; face?: string }
export type Saved = { id: number; faces: string[]; apart: number[] }

type Look = Float32Array
// `together` counts the pictures each other person was in as well: those are proven to be different
// people. `same` counts how often someone never seen together with this person looked just like them.
// `others` is how alike the people seen beside them are to them.
// `proof` is how many more clearly fitting pictures someone who came back needs before anything is
// learned from them. Until then the real person can still walk in and be recognised instead.
type Picture = { look: Look; raw: string }
type Person = { id: number; gallery: Picture[]; faces: Picture[]; frames: number; seen: number; together: Map<number, number>; same: Map<number, number>; proof: number; others: number }
// `tries` adds up how well a track without an identity fits everyone, since it lost or never had one.
// `was` is who the track clearly was when last seen, if it has been followed without a doubt since.
type Track = { id: number; sure: boolean; was: number; box: Box; look: Look; seen: number; scores: Map<number, number>; clear: Picture[]; faces: Picture[]; tries: { t: number; sums: Map<number, number>; n: number } }

// How alike a track must be to someone's gallery to be recognised as them. On recordings the
// same person scores about 0.85 and different people about 0.6.
const SAME = 0.69
// Someone who has been out of view may be a stranger in similar clothes, who can reach that for a
// moment. To be taken for a person who left, one must fit them better than others in the room do: by
// STEADY for a while, or by SURE at once. In daylight people look less alike than in the evening.
const AWAY = 1000 // ms
const STEADY = 0.11
const SURE = 0.15
const LEAST = 0.62
// Nothing is learned from them until they fit by this much, CONFIRM times.
const PROOF = 0.19
const OTHERS = 0.58 // how alike others are to someone never seen beside anybody
const MOST = 0.61 // and the most this counts for
// Someone who comes this close to that gets longer to prove it before they count as new.
const MAYBE = 0.07
const WAIT = 4
const WHILE = 900 // ms
// Someone followed without a break may look this different (an unusual pose) and stay themselves.
// Someone partly hidden may too: the picture of them is mostly of whoever is in front, so they
// are matched to whichever missing person fits best, until they are clear enough to be sure.
const STAY = 0.5
// Being followed from the last frame counts this much, enough only to break near ties.
const FOLLOWED = 0.04
// Clear frames in which a person matches nobody known before they get a new identity.
const CONFIRM = 10
const GALLERY = 32
const COPY = 0.93 // looks this alike are the same picture twice
// Two frames in a row less alike than this are not the same person, wherever they stand.
const ALIKE = 0.65
const LINK = 1000 // ms a track survives without a detection
const PAUSE = 5000 // ms without any pictures, as when a song loads, that everyone in the last one survives
const CROWDED = 0.15 // share of the smaller box covered by someone else
const COVERED = 0.35 // share of someone's box covered by others before a picture of the one in front is mixed too
const BLENDED = 0.8 // pictures this alike of two overlapping people are mostly of the same one
const SWITCHED = 0.08 // how much better someone else must fit before a figure's history is dropped
const SMOOTH = 0.6
const REMEMBER = 12 // most people saved
const APART = 5 // pictures two people must share to be proven different
// Close to the camera and standing back, someone looks so different that they can end up as two
// people. Once one of them clearly fits both, this often, they are made one again.
const RECENT = 10000 // ms: someone partly hidden is matched loosely only to people seen this recently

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
function score(gallery: Picture[], look: Look) {
  if (!gallery.length) return 0
  const best = gallery.map(g => alike(g.look, look)).sort((a, b) => b - a).slice(0, 3)
  return best.reduce((a, b) => a + b, 0) / best.length
}

// Keeps a gallery varied: near copies are skipped, and when full the most repeated look goes.
function remember(gallery: Picture[], look: Look, raw: string, most = GALLERY, copy = COPY) {
  if (gallery.some(g => alike(g.look, look) > copy)) return
  gallery.push({ look, raw })
  if (gallery.length <= most) return
  let closest = -1
  let drop = 0
  for (let i = 0; i < gallery.length; i++)
    for (let j = 0; j < i; j++) {
      const a = alike(gallery[i].look, gallery[j].look)
      if (a > closest) [closest, drop] = [a, j]
    }
  gallery.splice(drop, 1)
}

const enough = (p: Person, more: number) => Math.max(LEAST, Math.min(MOST, p.others) + more)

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
  private last = 0
  // Identities that turned out to be the same person in the last update: [gone, kept].
  merged: [number, number][] = []

  constructor(saved: Saved[] = []) {
    this.people = saved.map(p => ({ id: p.id, gallery: [], faces: p.faces.map(raw => ({ raw, look: decode(raw) })), frames: 1000, seen: -Infinity, together: new Map(p.apart.map(id => [id, APART])), same: new Map(), proof: 0, others: OTHERS }))
    this.next = Math.max(0, ...saved.map(p => p.id)) + 1
  }

  // A song is over. Before the next one people may change clothes, and others may join in: forget
  // how everyone looked. Only those whose faces are known stay.
  forgetClothes() {
    this.people = this.people.filter(p => p.faces.length)
    for (const p of this.people) Object.assign(p, { gallery: [], same: new Map(), proof: 0, others: OTHERS })
    this.tracks = []
  }

  // Everyone whose face was seen, keeping the given ids first.
  save(keep: number[] = []): Saved[] {
    const known = this.people.filter(p => p.faces.length)
    const kept = known.filter(p => keep.includes(p.id))
    const others = known.filter(p => !keep.includes(p.id) && p.frames > 30).slice(-Math.max(0, REMEMBER - kept.length))
    return [...kept, ...others].map(p => ({ id: p.id, faces: p.faces.map(g => g.raw), apart: [...p.together].filter(([, n]) => n >= APART).map(([id]) => id) }))
  }

  knows(id: number) {
    return this.people.some(p => p.id === id)
  }

  private different(a: Person, b: Person) {
    return Math.max(a.together.get(b.id) ?? 0, b.together.get(a.id) ?? 0) >= APART
  }

  // Whether two identities were seen side by side, and so can't be the same person.
  apart(a: number, b: number) {
    const [one, two] = [a, b].map(id => this.people.find(p => p.id === id))
    return !!one && !!two && this.different(one, two)
  }

  // Makes one person of two identities that were never seen side by side and prove to be the same.
  private merge(tracks: Track[]) {
    this.merged = []
    for (const t of tracks) {
      const person = this.people.find(p => p.id === t.id)
      if (!person || !t.sure) continue
      const was = t.was
      t.was = person.proof ? 0 : person.id
      if (person.proof) continue
      for (const other of this.people) {
        if (other === person || this.tracks.some(o => o !== t && o.id === other.id) || this.different(person, other)) continue
        // Followed all along while turning from one into the other, or clearly fitting both.
        if (other.id !== was) {
          if (score(other.gallery, t.look) < enough(other, PROOF)) continue
          person.same.set(other.id, (person.same.get(other.id) ?? 0) + 1)
          if (person.same.get(other.id)! < CONFIRM) continue
        }
        const [kept, gone] = person.id < other.id ? [person, other] : [other, person]
        for (const g of gone.gallery) remember(kept.gallery, g.look, g.raw)
        for (const [id, n] of gone.together) kept.together.set(id, Math.max(n, kept.together.get(id) ?? 0))
        kept.frames += gone.frames
        kept.seen = Math.max(kept.seen, gone.seen)
        this.people = this.people.filter(p => p !== gone)
        for (const p of this.people) if (p.together.has(gone.id)) p.together.set(kept.id, Math.max(p.together.get(gone.id)!, p.together.get(kept.id) ?? 0))
        for (const o of this.tracks) {
          if (o.id === gone.id) o.id = kept.id
          if (o.was === gone.id) o.was = kept.id
          o.scores.delete(gone.id)
        }
        this.merged.push([gone.id, kept.id])
        break
      }
    }
  }

  // The identity of each detection, or 0 while someone new is still being looked at.
  update(found: Detection[], now: number): number[] {
    const looks = found.map(d => decode(d.look))
    const overlaps = (d: Detection, o: Detection) => d !== o && shared(d.box, o.box) > CROWDED * Math.min(area(d.box), area(o.box))
    // Whoever stands behind is partly covered, so their picture shows someone else too. So does the one in front's, if they overlap a lot.
    const crowded = found.map(d => found.some(o => overlaps(d, o) && (behind(d, o) || shared(d.box, o.box) > COVERED * area(d.box))))
    // A picture that looks just like the person in front is mostly of them, and says little about who is behind.
    const blended = found.map((d, i) => found.some((o, k) => overlaps(d, o) && behind(d, o) && alike(looks[i], looks[k]) > BLENDED))

    const old = this.tracks.filter(t => now - t.seen < LINK || (t.seen === this.last && now - t.seen < PAUSE))
    this.last = now
    const links = match(found.map((d, i) => old.map(t => {
      const same = alike(looks[i], t.look) - ALIKE
      return same > 0 ? iou(d.box, t.box) - 0.3 + same * 3 : 0
    })))
    const tracks = found.map((d, i): Track => {
      const before = links[i] >= 0 ? old[links[i]] : undefined
      if (before && (crowded[i] || iou(d.box, before.box) < 0.5)) before.was = 0
      return before ? Object.assign(before, { box: d.box, look: looks[i], seen: now }) : { id: 0, sure: false, was: 0, box: d.box, look: looks[i], seen: now, scores: new Map(), clear: [], faces: [], tries: { t: now, sums: new Map(), n: 0 } }
    })
    this.tracks = [...tracks, ...old.filter(t => !tracks.includes(t))]

    tracks.forEach((t, i) => {
      // Clearly someone else now: forget the old scores at once instead of fading them out.
      const raw = this.people.map(p => score(p.gallery, looks[i]))
      const own = this.people.findIndex(p => p.id === t.id)
      if (own >= 0 && Math.max(...raw) - raw[own] > SWITCHED) t.scores.clear()
      this.people.forEach((p, k) => {
        const before = t.scores.get(p.id) ?? raw[k]
        t.scores.set(p.id, before + (raw[k] - before) * SMOOTH)
      })
      if (t.id) t.tries = { t: now, sums: new Map(), n: 0 }
      else if (!crowded[i]) {
        t.tries.n++
        this.people.forEach((p, k) => t.tries.sums.set(p.id, (t.tries.sums.get(p.id) ?? 0) + raw[k]))
      }
    })

    const people = this.people
    const gain = (t: Track, p: Person, hidden: boolean) => {
      const s = t.scores.get(p.id)!
      const follows = t.id === p.id
      if (!follows && now - p.seen > AWAY && s < enough(p, SURE)) {
        const { t: from, sums, n } = t.tries
        if (n < 3 || now - from < WHILE || (sums.get(p.id) ?? 0) / n < enough(p, STEADY)) return 0
        return s - STAY + 0.05
      }
      return s > ((hidden && now - p.seen < RECENT) || (follows && t.sure) ? STAY : SAME) ? s - STAY + 0.05 + (follows ? FOLLOWED : 0) : 0
    }
    const picks = match(tracks.map((t, i) => people.map(p => gain(t, p, crowded[i]) * (blended[i] ? 0.3 : 1))))
    tracks.forEach((t, i) => {
      const id = picks[i] >= 0 ? people[picks[i]].id : 0
      const back = people[picks[i]]
      if (back && t.id !== id && now - back.seen > AWAY) back.proof = CONFIRM
      t.sure = id > 0 && (!crowded[i] || (t.sure && t.id === id))
      t.id = id
      if (crowded[i]) return
      if (!t.id) {
        // Someone bent over at the edge of the shot is no basis for a new identity: wait for a face and shoulders.
        if ([0, 1, 2].some(j => found[i].pose[j][2] < 0.5)) return
        t.clear.push({ look: looks[i], raw: found[i].look })
        const maybe = this.people.some(p => !tracks.some(o => o.id === p.id) && (t.tries.sums.get(p.id) ?? 0) / t.tries.n > enough(p, STEADY) - MAYBE)
        if (t.clear.length < CONFIRM * (maybe ? WAIT : 1)) return
        const person: Person = { id: this.next++, gallery: [], faces: [], frames: 0, seen: now, together: new Map(), same: new Map(), proof: 0, others: OTHERS }
        for (const c of t.clear) remember(person.gallery, c.look, c.raw)
        this.people = [...this.people, person]
        t.id = person.id
        t.sure = true
      }
      t.clear = []
      const person = this.people.find(p => p.id === t.id)!
      person.frames++
      // Learn this look, unless it is as much like someone proven to be a different person.
      const own = score(person.gallery, looks[i])
      if (person.proof) {
        if (own > enough(person, PROOF)) person.proof--
        return
      }
      if (this.people.every(p => p === person || !this.different(p, person) || score(p.gallery, looks[i]) < own - 0.05)) remember(person.gallery, looks[i], found[i].look)
    })
    for (const t of tracks) {
      const person = this.people.find(p => p.id === t.id)
      if (!person) continue
      person.seen = now
      if (!t.sure || person.proof) continue
      for (const o of tracks) {
        const other = this.people.find(p => p.id === o.id)
        if (o === t || !o.sure || !other || other.proof) continue
        person.together.set(o.id, (person.together.get(o.id) ?? 0) + 1)
        if (this.different(person, other) && t.scores.has(o.id)) other.others += (t.scores.get(o.id)! - other.others) * 0.02
      }
    }
    this.merge(tracks.filter((_, i) => !crowded[i]))
    return tracks.map(t => t.id)
  }
}
