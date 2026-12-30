// Ties identities (identity.ts) to player numbers. In the lobby each player in turn holds a hand
// above their head, and whoever does is locked to that player number. From then on that player is
// that identity and nobody else, wherever they move, also after leaving and coming back.
//
// A player number nobody has claimed borrows someone in view, so the camera check works and the
// game can be played without locking in. Once the song starts it keeps that person too.
//
// No browser dependencies: the replay test bench (tools/replay.ts) runs this same code.
import type { Pose } from './api'
import { Identities, type Detection, type Saved } from './identity'

// How long a hand must be held up to claim a player number, in ms.
export const HOLD = 700
// In the lobby, an unclaimed player number lets go of someone out of view this long.
const RELEASE = 3000

const raised = (pose: Pose) => pose[0][2] > 0.5 && [5, 6].some(w => pose[w][2] > 0.5 && pose[w][1] < pose[0][1])
const centre = (d: Detection) => (d.box[0] + d.box[2]) / 2

export type PlayersState = { players: number; slots: number[]; locked: boolean[]; people: Saved[] }

export class Players {
  private identities: Identities
  slots: number[]
  locked: boolean[]
  private seen = new Map<number, number>()
  private raise: { id: number; since: number; held: number } | null = null

  constructor(
    readonly players: number,
    saved?: PlayersState,
  ) {
    this.identities = new Identities(saved?.people)
    this.slots = Array.from({ length: players }, (_, k) => (saved?.locked[k] ? saved.slots[k] : 0))
    this.locked = this.slots.map(id => id > 0)
  }

  save(): PlayersState {
    return { players: this.players, slots: this.slots, locked: this.locked, people: this.identities.save(this.slots.filter(Boolean)) }
  }

  // The player number waiting to be claimed, or -1 when all are.
  get next() {
    return this.locked.indexOf(false)
  }

  get hold() {
    return this.raise ? Math.min(1, this.raise.held / HOLD) : 0
  }

  resetLocks() {
    this.locked.fill(false)
    this.slots.fill(0)
    this.raise = null
  }

  update(found: Detection[], now: number, claiming: boolean) {
    const ids = this.identities.update(found, now)
    ids.forEach(id => id && this.seen.set(id, now))
    const claimed = (id: number) => this.slots.some((s, k) => this.locked[k] && s === id)

    let locked = -1
    const hands = claiming && this.next >= 0 ? ids.filter((id, i) => id && !claimed(id) && raised(found[i].pose)) : []
    if (hands.length === 1) {
      const id = hands[0]
      const since = this.raise?.id === id ? this.raise.since : now
      this.raise = { id, since, held: now - since }
      if (this.raise.held >= HOLD) {
        locked = this.next
        this.slots = this.slots.map(s => (s === id ? 0 : s))
        this.slots[locked] = id
        this.locked[locked] = true
        this.raise = null
      }
    } else this.raise = null

    if (claiming) this.slots = this.slots.map((s, k) => (this.locked[k] || now - (this.seen.get(s) ?? -Infinity) < RELEASE ? s : 0))
    const free = found
      .map((d, i) => ({ id: ids[i], x: centre(d) }))
      .filter(d => d.id && !this.slots.includes(d.id))
      .sort((a, b) => a.x - b.x)
    this.slots = this.slots.map(s => s || (free.shift()?.id ?? 0))

    const poses = this.slots.map(id => (id ? (found[ids.indexOf(id)]?.pose ?? null) : null))
    return { poses, ids, locked }
  }
}
