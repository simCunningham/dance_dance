// Replay test bench: runs the game's identity code (frontend/src/players.ts) over a recording,
// frame by frame as the game would, and reports identities on the wrong person, people without an
// identity, and player numbers that changed hands. See tools/replay.sh.
//
// If the recording has a truth.json (for each frame of people.json, the real person's number for
// each detection, or -1 if unsure) it also checks harder versions of the same tape: people
// leaving and returning, the page reloading, and newcomers.
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import type { Detection } from '../frontend/src/identity'
import { Players, type PlayersState } from '../frontend/src/players'

type Row = { t: number; people: Detection[]; truth: number[] }
type Entry = { t: number; kind: string; phase?: string; slots?: number[]; claiming?: boolean; ms?: number; people?: Detection[] }

const folder = process.argv[2]
const read = (name: string) => (existsSync(join(folder, name)) ? JSON.parse(readFileSync(join(folder, name), 'utf8')) : null)
const truth: number[][] | null = read('truth.json')
const log: Entry[] = read('log.json') ?? []
// Everyone found in the video (tools/detect_recording.py), or else what the game itself saw.
const found: { t: number; people: Detection[] }[] = read('people.json') ?? log.filter(e => e.people).map(e => ({ t: e.t - (e.ms ?? 0), people: e.people! }))
const rows: Row[] = found.map((r, i) => ({ ...r, truth: truth?.[i] ?? r.people.map(() => -1) }))
const count = Math.max(1, ...log.map(e => e.slots?.length ?? 1))
const seen = log.filter(e => e.kind === 'frame')
const claimingAt = (t: number) => (seen.findLast(e => e.t <= t) ?? seen[0])?.claiming ?? false
const seconds = (t: number) => `${(t / 1000).toFixed(1)}s`

function play(rows: Row[], reloadAt = Infinity) {
  let players = new Players(count)
  return rows.map((r, i) => {
    if (r.t >= reloadAt && rows[i - 1]?.t < reloadAt) players = new Players(count, JSON.parse(JSON.stringify(players.save())) as PlayersState)
    const { ids } = players.update(r.people, r.t, claimingAt(r.t))
    return { t: r.t, ids, slots: [...players.slots], locked: [...players.locked] }
  })
}

// Each real person's identity is the one they were given most; every other one is a mistake.
function check(rows: Row[], out: ReturnType<typeof play>) {
  const tally = new Map<number, Map<number, number>>()
  rows.forEach((r, k) => r.truth.forEach((who, i) => {
    if (who < 0 || !out[k].ids[i]) return
    const m = tally.get(who) ?? tally.set(who, new Map()).get(who)!
    m.set(out[k].ids[i], (m.get(out[k].ids[i]) ?? 0) + 1)
  }))
  const real = new Map([...tally].map(([who, m]) => [who, [...m].sort((a, b) => b[1] - a[1])[0][0]]))
  const wrong: string[] = []
  let unnamed = 0
  let total = 0
  rows.forEach((r, k) => r.truth.forEach((who, i) => {
    if (who < 0) return
    total++
    if (!out[k].ids[i]) unnamed++
    else if (out[k].ids[i] !== real.get(who)) wrong.push(`${seconds(r.t)} person ${who} as #${out[k].ids[i]}`)
  }))
  const distinct = new Set(real.values()).size === real.size
  return { people: Object.fromEntries(real), distinct, checked: total, wrong: wrong.length, unnamed, examples: wrong.filter((_, i) => i % Math.ceil(wrong.length / 8) === 0) }
}

const began = performance.now()
const out = play(rows)
const ms = (performance.now() - began) / rows.length
writeFileSync(join(folder, 'replay.json'), JSON.stringify(out))
const changes: string[] = []
out.forEach((o, k) => k && o.slots.forEach((s, j) => s !== out[k - 1].slots[j] && changes.push(`${seconds(o.t)} P${j + 1}: #${out[k - 1].slots[j]} -> #${s}`)))
const ids = [...new Set(out.flatMap(o => o.ids))].filter(Boolean)
console.log({ frames: rows.length, msPerFrame: +ms.toFixed(2), identities: ids.map(id => `#${id}: ${out.filter(o => o.ids.includes(id)).length} frames`), playerChanges: changes })

if (truth) {
  const without = (who: number, from: number, to: number) =>
    rows.map(r => {
      const keep = r.people.map((_, i) => r.t < from || r.t > to || r.truth[i] === 1 - who)
      return { ...r, people: r.people.filter((_, i) => keep[i]), truth: r.truth.filter((_, i) => keep[i]) }
    })
  const test = (name: string, rows: Row[], reload?: number) => {
    const r = check(rows, play(rows, reload))
    if (r.wrong || !r.distinct) process.exitCode = 1
    console.log(name.padEnd(46), JSON.stringify(r))
  }
  test('as recorded', rows)
  test('person 0 leaves 30-70s', without(0, 30000, 70000))
  test('person 1 leaves 30-70s', without(1, 30000, 70000))
  test('both leave, page reloads', rows.filter(r => r.t < 40000 || r.t > 60000), 50000)
  test('person 0 first arrives at 60s', without(0, 0, 60000))
  test('person 1 first arrives at 60s', without(1, 0, 60000))
  test('camera drops 2s of every 6s', rows.filter(r => r.t % 6000 > 2000))
  test('slow computer, 5 frames a second', rows.filter((_, i) => i % 3 === 0))
  test('slow computer, 2 frames a second', rows.filter((_, i) => i % 8 === 0))
  // The picture flips left to right in an instant, so everyone is suddenly somewhere else.
  const flip = (r: Row) => (Math.floor(r.t / 5000) % 2 ? { ...r, people: r.people.map(p => ({ ...p, box: [1 - p.box[2], p.box[1], 1 - p.box[0], p.box[3]] as Detection['box'] })) } : r)
  test('everyone jumps across the room every 5s', rows.map(flip))
  test('tape starts at 45s, reload at 80s', rows.filter(r => r.t > 45000), 80000)
}
