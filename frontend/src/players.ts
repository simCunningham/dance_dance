// Ties identities (identity.ts) to player numbers. In the lobby each player in turn holds a hand
// above their head, and whoever does is locked to that player number. From then on that player is
// that identity and nobody else, wherever they move, also after leaving and coming back.
//
// A player number nobody has claimed borrows someone in view, so the camera check works and the
// game can be played without locking in. Once the song starts it keeps that person too. One whose
// owner is gone is lent to someone who might be them, so nobody dances without a figure.
//
// No browser dependencies: the replay test bench (tools/replay.ts) runs this same code.
import type { Pose } from './api'
import { Identities, type Detection, type Saved } from './identity'

// How long a hand must be held up to claim a player number, in ms.
export const HOLD = 700
// In the lobby, an unclaimed player number lets go of someone out of view this long.
const RELEASE = 3000

// Hand above the head and elbow above the shoulder, so that touching your hair does not count.
const raised = (pose: Pose) => pose[0][2] > 0.5 && [5, 6].some(w => pose[w][2] > 0.5 && pose[w][1] < pose[0][1] && pose[w - 2][1] < pose[w - 4][1])
const centre = (d: Detection) => (d.box[0] + d.box[2]) / 2

export type PlayersState = { players: number; slots: number[]; locked: boolean[]; people: Saved[] }

export class Players {
  private identities: Identities
  // Who locked in as each player number, 0 for nobody yet.
  private owners: number[]
  // Who each player number follows now: its owner, or someone standing in for them.
  slots: number[]
  private seen = new Map<number, number>()
  private raise: { id: number; since: number; held: number } | null = null
  // The player number waiting to be claimed, or -1 when all are. When someone in the lobby has no
  // number of their own, that can be one whose owner is gone.
  next = 0

  constructor(
    readonly players: number,
    saved?: PlayersState,
  ) {
    this.identities = new Identities(saved?.people)
    this.owners = Array.from({ length: players }, (_, k) => (saved?.locked[k] ? saved.slots[k] : 0))
    this.slots = Array.from({ length: players }, (_, k) => saved?.slots[k] ?? 0)
    this.next = this.owners.indexOf(0)
  }

  get locked() {
    return this.owners.map(id => id > 0)
  }

  save(): PlayersState {
    const slots = this.owners.map((id, k) => id || this.slots[k])
    return { players: this.players, slots, locked: this.locked, people: this.identities.save(slots.filter(Boolean)) }
  }

  get hold() {
    return this.raise ? Math.min(1, this.raise.held / HOLD) : 0
  }

  resetLocks() {
    this.owners.fill(0)
    this.slots.fill(0)
    this.raise = null
    this.next = 0
  }

  update(found: Detection[], now: number, claiming: boolean) {
    const ids = this.identities.update(found, now)
    for (const [gone, kept] of this.identities.merged) this.rename(gone, kept)
    ids.forEach(id => id && this.seen.set(id, now))
    const gone = (id: number) => now - (this.seen.get(id) ?? -Infinity) > RELEASE

    this.next = this.owners.indexOf(0)
    if (claiming && this.next < 0 && ids.some(id => id && !this.owners.includes(id))) this.next = this.owners.findIndex(gone)
    let locked = -1
    const hands = claiming && this.next >= 0 ? ids.filter((id, i) => id && !this.owners.includes(id) && raised(found[i].pose)) : []
    if (hands.length === 1) {
      const id = hands[0]
      const since = this.raise?.id === id ? this.raise.since : now
      this.raise = { id, since, held: now - since }
      if (this.raise.held >= HOLD) {
        locked = this.next
        this.owners[locked] = id
        this.raise = null
        this.next = this.owners.indexOf(0)
      }
    } else this.raise = null

    // Owners come first. Whoever stands in keeps the number until its owner is back or they leave;
    // in a song, a number without an owner stays with whoever it started with.
    this.slots = this.slots.map((id, k) => {
      const owner = this.owners[k]
      if (owner && !gone(owner)) return owner
      const keeps = id && !this.owners.includes(id) && (!gone(id) || (!claiming && !owner))
      return keeps ? id : 0
    })
    const free = found
      .map((d, i) => ({ id: ids[i], x: centre(d) }))
      .filter(d => d.id && !this.slots.includes(d.id) && !this.owners.includes(d.id))
      .sort((a, b) => a.x - b.x)
    this.slots = this.slots.map((id, k) => {
      if (id) return id
      // Nobody seen side by side with the owner can stand in for them, for they are someone else.
      // Anyone else may well be the owner, not recognised.
      const i = free.findIndex(d => !this.owners[k] || !this.identities.apart(d.id, this.owners[k]))
      return i >= 0 ? free.splice(i, 1)[0].id : this.owners[k]
    })

    const poses = this.slots.map(id => (id ? (found[ids.indexOf(id)]?.pose ?? null) : null))
    return { poses, ids, locked }
  }

  // Two identities turned out to be one person. One person can't be two players, so they stay
  // the lowest number they locked in as.
  private rename(gone: number, kept: number) {
    const once = (list: number[]) => list.map(id => (id === gone ? kept : id)).map((id, k, all) => (id === kept && all.indexOf(id) !== k ? 0 : id))
    this.owners = once(this.owners)
    this.slots = once(this.slots)
    this.seen.set(kept, Math.max(this.seen.get(gone) ?? -Infinity, this.seen.get(kept) ?? -Infinity))
    if (this.raise?.id === gone) this.raise.id = kept
  }
}
