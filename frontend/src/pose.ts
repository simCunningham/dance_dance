// The camera, and who is who in it. Each frame goes to the game server on this computer, which
// finds everyone and describes how they look (backend/dance/people.py). players.ts then works
// out which player each person is.
import type { Pose } from './api'
import type { Detection } from './identity'
import { Players } from './players'
import { note } from './record'

let camera: Promise<HTMLVideoElement> | undefined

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

export const fullBody = (pose: Pose | null) => !!pose && [1, 2, 7, 8, 11, 12].every(i => pose[i][2] > 0.5)

const STORE = 'danceDanceFaces'
// Everyone whose face is known is remembered this long after the last game, so that people keep the
// same identities and player numbers when the page reloads. What they wore is never saved.
const KEEP = 3600 * 1000
let players: Players | undefined
let stored = 0

function load(count: number) {
  localStorage.removeItem('danceDancePeople') // an older version saved outfits here
  try {
    const saved = JSON.parse(localStorage.getItem(STORE) ?? 'null')
    if (saved && Date.now() - saved.at < KEEP) return new Players(count, saved.state)
  } catch {
    // Unreadable or from an older version: start afresh.
  }
  return new Players(count)
}

function store() {
  stored = Date.now()
  try {
    localStorage.setItem(STORE, JSON.stringify({ at: stored, state: players!.save() }))
  } catch {
    // Storage full or blocked: people are still remembered until the page reloads.
  }
}

// Which player number is waiting to be claimed (-1 when everyone is locked in), how far through
// holding a hand up the claimer is, from 0 to 1, and which player numbers are claimed.
export const lockStatus = () => ({ next: players?.next ?? 0, hold: players?.hold ?? 0, locked: players?.locked ?? [] })

// Forget who claimed a player number, so that someone else can.
export function resetLock(player: number) {
  players?.resetLocks(player)
  if (players) store()
}

// Finds the players in a picture of the camera: each player's pose, or null if out of view.
export async function track(picture: HTMLCanvasElement, count: number, claiming: boolean) {
  const at = performance.now()
  const jpeg = await new Promise<Blob | null>(done => picture.toBlob(done, 'image/jpeg', 0.85))
  const response = await fetch('/api/people', { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: jpeg })
  if (!response.ok) throw new Error(`the game server answered ${response.status}`)
  const found: Detection[] = await response.json()
  players ??= load(count)
  if (players.players !== count) players.resize(count)
  const { poses, ids, locked } = players.update(found, at, claiming)
  note('frame', { ms: Math.round(performance.now() - at), people: found, ids, slots: [...players.slots], locked: [...players.locked], claiming })
  if (locked >= 0) note('lock', { slot: locked, id: players.slots[locked] })
  if (locked >= 0 || Date.now() - stored > 2000) store()
  return poses
}
