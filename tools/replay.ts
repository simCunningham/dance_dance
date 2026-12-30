// Replay test bench: runs the game's identity code (frontend/src/players.ts) over a recording,
// frame by frame as the game would, and reports identities on the wrong person, people without an
// identity, and player numbers that changed hands. See tools/replay.sh.
//
// If the recording has a truth.json (for each frame of people.json, the real person's number for
// each detection, or -1 if unsure) it also checks harder versions of the same tape: people
// leaving and returning, the page reloading, and newcomers.
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import type { Detection } from '../frontend/src/identity'
import { Players, type PlayersState } from '../frontend/src/players'

type Row = { t: number; people: Detection[]; truth: number[] }
type Entry = { t: number; kind: string; phase?: string; slots?: number[]; locked?: boolean[]; claiming?: boolean; ms?: number; people?: Detection[] }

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

// When Redo was pressed: locks only ever let go by that.
const redos = seen.filter((e, i) => i && e.locked && !e.locked.some(Boolean) && seen[i - 1].locked?.some(Boolean)).map(e => e.t)

function play(rows: Row[], reloadAt = Infinity, saved?: PlayersState) {
  let players = new Players(count, saved)
  return rows.map((r, i) => {
    if (r.t >= reloadAt && rows[i - 1]?.t < reloadAt) players = new Players(count, JSON.parse(JSON.stringify(players.save())) as PlayersState)
    if (i && redos.some(t => t > rows[i - 1].t && t <= r.t)) players.resetLocks()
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
  // During the song, someone in view who is nobody's player: their figure is missing.
  let playing = 0
  const missing: string[] = []
  let total = 0
  rows.forEach((r, k) => r.truth.forEach((who, i) => {
    if (who < 0) return
    total++
    if (!claimingAt(r.t) && count > 1) {
      playing++
      if (!out[k].slots.includes(out[k].ids[i])) missing.push(`${seconds(r.t)} person ${who} (#${out[k].ids[i]}), players ${out[k].slots.map(s => `#${s}`).join(' ')}`)
    }
    if (!out[k].ids[i]) unnamed++
    else if (out[k].ids[i] !== real.get(who)) wrong.push(`${seconds(r.t)} person ${who} as #${out[k].ids[i]}`)
  }))
  const distinct = new Set(real.values()).size === real.size
  // During the song, a player's figure on someone else than the person it is on most.
  const figures = out[0].slots.map((_, j) => rows.flatMap((r, k) => (claimingAt(r.t) ? [] : r.truth.filter((who, i) => who >= 0 && out[k].slots[j] && out[k].ids[i] === out[k].slots[j]).map(who => ({ who, t: r.t })))))
  const jumps = figures.flatMap((f, j) => {
    const ones = f.filter(x => x.who === 1).length
    return f.filter(x => x.who !== (ones * 2 > f.length ? 1 : 0)).map(x => `${seconds(x.t)} P${j + 1} on person ${x.who}`)
  })
  return { people: Object.fromEntries(real), distinct, checked: total, wrong: wrong.length, unnamed, missing: `${Math.round((100 * missing.length) / (playing || 1))}%`, jumps: jumps.length, examples: [jumps, wrong, missing].flatMap(list => list.filter((_, i) => i % Math.ceil(list.length / 8) === 0)) }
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
  const test = (name: string, rows: Row[], reload?: number, saved?: PlayersState) => {
    const r = check(rows, play(rows, reload, saved))
    if (r.wrong || r.jumps || !r.distinct) process.exitCode = 1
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
  test('barely working, 1 look every 1.2s', rows.filter((_, i) => i % 13 === 0))
  test('3s pause every 15s', rows.filter(r => r.t % 15000 > 3000))
  // The picture flips left to right in an instant, so everyone is suddenly somewhere else.
  const flip = (r: Row) => (Math.floor(r.t / 5000) % 2 ? { ...r, people: r.people.map(p => ({ ...p, box: [1 - p.box[2], p.box[1], 1 - p.box[0], p.box[3]] as Detection['box'] })) } : r)
  test('everyone jumps across the room every 5s', rows.map(flip))
  test('tape starts at 45s, reload at 80s', rows.filter(r => r.t > 45000), 80000)
  // Remembering everyone from the other recordings, in other clothes, and having seen today's players
  // only in the first seconds, when they are often close to the camera to click.
  const others = readdirSync(dirname(folder)).filter(f => f !== basename(folder) && existsSync(join(dirname(folder), f, 'people.json'))).sort()
  let saved: PlayersState | undefined
  for (const f of [...others, '']) {
    const before = new Players(count, saved)
    const start: Row[] = f ? JSON.parse(readFileSync(join(dirname(folder), f, 'people.json'), 'utf8')) : rows.filter(r => r.t < 14000)
    for (const r of start) before.update(r.people, r.t, true)
    saved = JSON.parse(JSON.stringify(before.save())) as PlayersState
  }
  test('remembers people in other clothes', rows, undefined, saved)
  test('the same, 5 frames a second', rows.filter((_, i) => i % 3 === 0), undefined, saved)
}
