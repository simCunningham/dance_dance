// Ties identities (identity.ts) to player numbers. In the lobby each player in turn holds a hand
// above their head, and whoever does is locked to that player number. From then on that player is
// that identity and nobody else, wherever they move, also after leaving and coming back.
//
// A player number nobody has claimed borrows someone in view, so the camera check works and the
// game can be played without locking in. Once the song starts that person is locked in too. In the
// lobby, a number whose owner is gone is lent to someone else in view, who can claim it with a raised
// hand. In a song nobody new becomes a player by walking through.
//
// No browser dependencies: the replay test bench (tools/replay.ts) runs this same code.
import type { Pose } from './api'
import { Identities, type Detection, type Saved } from './identity'

// How long a hand must be held up to claim a player number, in ms.
export const HOLD = 700
// In the lobby, an unclaimed player number lets go of someone out of view this long.
const RELEASE = 3000
// In a song, how long someone must be in view to take a player number that nobody has, in ms.
const STAYS = 4000
// In the lobby, how long a player must be away before just anyone can stand in for them, in ms.
const LEFT = 10000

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
  // When each identity last came into view.
  private since = new Map<number, number>()
  private lobby = true
  private raise: { id: number; since: number; held: number } | null = null
  // The player number waiting to be claimed, or -1 when all are. When someone in the lobby has no
  // number of their own, that can be one whose owner is gone.
  next = 0

  constructor(
    public players: number,
    saved?: PlayersState,
  ) {
    this.identities = new Identities(saved?.people)
    this.owners = Array.from({ length: players }, (_, k) => (saved?.locked[k] ? saved.slots[k] : 0))
    this.slots = Array.from({ length: players }, (_, k) => saved?.slots[k] ?? 0)
    this.letGo()
  }

  // A player number can't belong to someone who will not be recognised.
  private letGo() {
    const known = (id: number) => (this.identities.knows(id) ? id : 0)
    this.owners = this.owners.map(known)
    this.slots = this.slots.map(known)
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

  // More or fewer people play: the others keep their number.
  resize(players: number) {
    this.players = players
    const fit = (list: number[]) => Array.from({ length: players }, (_, k) => list[k] ?? 0)
    this.owners = fit(this.owners)
    this.slots = fit(this.slots)
    this.raise = null
    this.next = this.owners.indexOf(0)
  }

  // Lets go of one player number, or all of them, for the next raised hand to claim.
  resetLocks(player?: number) {
    for (let k = 0; k < this.players; k++) if (player === undefined || k === player) this.owners[k] = this.slots[k] = 0
    this.raise = null
    this.next = this.owners.indexOf(0)
  }

  update(found: Detection[], now: number, claiming: boolean) {
    // Back in the lobby after a song: whoever can't be known by their face raises a hand again.
    if (claiming && !this.lobby) {
      this.identities.forgetClothes()
      this.letGo()
    }
    const ids = this.identities.update(found, now)
    for (const [gone, kept] of this.identities.merged) this.rename(gone, kept)
    const gone = (id: number) => now - (this.seen.get(id) ?? -Infinity) > RELEASE
    ids.forEach(id => id && gone(id) && this.since.set(id, now))
    ids.forEach(id => id && this.seen.set(id, now))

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

    // Starting a song locks in whoever an unclaimed number shows, so that nobody else becomes a
    // player halfway, whoever walks through.
    if (!claiming && this.lobby) this.owners = this.owners.map((id, k) => id || this.slots[k])
    this.lobby = claiming
    // Owners come first. Whoever stands in for one keeps the number until the owner is back, or in
    // the lobby until they leave.
    this.slots = this.slots.map((id, k) => {
      const owner = this.owners[k]
      if (owner && !gone(owner)) return owner
      return id && !this.owners.includes(id) && (!claiming || !gone(id)) ? id : 0
    })
    // In a song nobody new can stand in for a player who left, and a number that nobody has only goes
    // to someone who stays: others are just passing by.
    const open = (k: number) => !this.slots[k] && (claiming || !this.owners[k])
    const free = found
      .map((d, i) => ({ id: ids[i], x: centre(d), size: d.box[3] - d.box[1] }))
      .filter(d => d.id && !this.slots.includes(d.id) && !this.owners.includes(d.id) && (claiming || now - this.since.get(d.id)! > STAYS))
      .sort((a, b) => b.size - a.size)
      .slice(0, this.slots.filter((_, k) => open(k)).length)
      .sort((a, b) => a.x - b.x)
    this.slots = this.slots.map((id, k) => {
      const owner = this.owners[k]
      // Someone seen side by side with the owner is not them, so they only stand in once the owner has
      // been away a while, as when other people play the next song. Anyone else may well be the owner,
      // not recognised.
      const i = open(k) ? free.findIndex(d => !owner || now - (this.seen.get(owner) ?? -Infinity) > LEFT || !this.identities.apart(d.id, owner)) : -1
      if (i < 0) return id || owner
      const taker = free.splice(i, 1)[0].id
      if (!claiming) this.owners[k] = taker
      return taker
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
    this.since.set(kept, Math.min(this.since.get(gone) ?? Infinity, this.since.get(kept) ?? Infinity))
    if (this.raise?.id === gone) this.raise.id = kept
  }
}
