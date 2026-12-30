// Replay test bench: runs the game's identity code (frontend/src/players.ts) over a recording,
// frame by frame as the game would, and reports identities on the wrong person, people without an
// identity, and player numbers that changed hands. See tools/replay.sh.
//
// If the recording has a truth.json (for each frame of people.json, the real person's number for
// each detection, or -1 if unsure) it also checks harder versions of the same tape: people
// leaving and returning, the page reloading, newcomers, and strangers who watch or walk through.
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

type Options = { reload?: number; saved?: PlayersState; players?: number; lobby?: (t: number) => boolean; before?: Row[] }

// `before` is a song they danced first.
function play(rows: Row[], { reload = Infinity, saved, players: number = count, lobby = claimingAt, before = [] }: Options = {}) {
  let players = new Players(number, saved)
  for (const r of before) players.update(r.people, r.t - 1e6, r.t < 14000)
  return rows.map((r, i) => {
    if (r.t >= reload && rows[i - 1]?.t < reload) players = new Players(number, JSON.parse(JSON.stringify(players.save())) as PlayersState)
    if (i && lobby === claimingAt && redos.some(t => t > rows[i - 1].t && t <= r.t)) players.resetLocks()
    const { ids } = players.update(r.people, r.t, lobby(r.t))
    return { t: r.t, ids, slots: [...players.slots], locked: [...players.locked] }
  })
}

// Each real person's identity is the one they were given most; every other one is a mistake. Only
// a new song may bring new identities, so each is counted on its own (`who` + 10 per song before).
function check(rows: Row[], out: ReturnType<typeof play>, lobby = claimingAt, playing = [0, 1]) {
  let song = 0
  const songs = rows.map((r, k) => (k && lobby(r.t) && !lobby(rows[k - 1].t) ? ++song : song))
  const tally = new Map<number, Map<number, number>>()
  rows.forEach((r, k) => r.truth.forEach((who, i) => {
    if (who < 0 || !out[k].ids[i]) return
    const key = who + 10 * songs[k]
    const m = tally.get(key) ?? tally.set(key, new Map()).get(key)!
    m.set(out[k].ids[i], (m.get(out[k].ids[i]) ?? 0) + 1)
  }))
  const real = new Map([...tally].map(([who, m]) => [who, [...m].sort((a, b) => b[1] - a[1])[0][0]]))
  const wrong: string[] = []
  let unnamed = 0
  // During the song, a player in view whose figure is missing. Someone passing right by the camera
  // with their head out of the shot has no figure to show yet.
  let danced = 0
  const missing: string[] = []
  let total = 0
  rows.forEach((r, k) => r.truth.forEach((who, i) => {
    if (who < 0) return
    total++
    if (!lobby(r.t) && out[k].slots.length >= playing.length && playing.includes(who) && [0, 1, 2].every(j => r.people[i].pose[j][2] > 0.5)) {
      danced++
      if (!out[k].slots.includes(out[k].ids[i])) missing.push(`${seconds(r.t)} person ${who} (#${out[k].ids[i]}), players ${out[k].slots.map(s => `#${s}`).join(' ')}`)
    }
    if (!out[k].ids[i]) unnamed++
    else if (out[k].ids[i] !== real.get(who + 10 * songs[k])) wrong.push(`${seconds(r.t)} person ${who} as #${out[k].ids[i]}`)
  }))
  const distinct = new Set([...real].map(([key, id]) => `${Math.floor(key / 10)} ${id}`)).size === real.size
  // During the song, a player's figure on someone else than the person it is on most.
  const figures = out[0].slots.map((_, j) => rows.flatMap((r, k) => (lobby(r.t) ? [] : r.truth.filter((who, i) => who >= 0 && out[k].slots[j] && out[k].ids[i] === out[k].slots[j]).map(who => ({ who, t: r.t })))))
  const jumps = figures.flatMap((f, j) => {
    const most = playing.map(who => ({ who, n: f.filter(x => x.who === who).length })).sort((a, b) => b.n - a.n)[0].who
    return f.filter(x => x.who !== most).map(x => `${seconds(x.t)} P${j + 1} on person ${x.who}`)
  })
  return { people: Object.fromEntries(real), distinct, checked: total, wrong: wrong.length, unnamed, missing: `${Math.round((100 * missing.length) / (danced || 1))}%`, jumps: jumps.length, examples: [jumps, wrong, missing].flatMap(list => list.filter((_, i) => i % Math.ceil(list.length / 8) === 0)) }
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
  const test = (name: string, rows: Row[], options: Options = {}, playing?: number[]) => {
    // A page that reloads opens in the lobby, where whoever is not recognised gets a new identity.
    const { reload } = options
    if (reload) options.lobby = t => (t >= reload && t < reload + 20000) || claimingAt(t)
    const out = play(rows, options)
    const from = reload ? rows.findIndex(r => r.t >= reload) : 0
    const r = check(rows.slice(from), out.slice(from), options.lobby, playing)
    if (r.wrong || r.jumps || !r.distinct) process.exitCode = 1
    console.log(name.padEnd(46), JSON.stringify(r))
  }
  test('as recorded', rows)
  test('person 0 leaves 30-70s', without(0, 30000, 70000))
  test('person 1 leaves 30-70s', without(1, 30000, 70000))
  test('both leave, page reloads', rows.filter(r => r.t < 40000 || r.t > 60000), { reload: 61000 })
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
  test('tape starts at 45s, reload at 80s', rows.filter(r => r.t > 45000), { reload: 80000 })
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
  // Those last ones are locked in. A tape that starts in the middle of a song gets a lobby of 20s.
  const early = claimingAt(rows[0].t) ? claimingAt : (t: number) => t < 20000
  test('remembers people in other clothes', rows, { saved, lobby: early })
  test('the same, 5 frames a second', rows.filter((_, i) => i % 3 === 0), { saved, lobby: early })

  // Only one of the two plays, and locks in with a raised hand; the other is just in the room.
  const lobby = (t: number) => t < 30000
  const clear = (who: number, from: number) => rows.find(r => r.t >= from && r.truth.some((w, i) => w === who && r.people[i].pose[0][2] > 0.6 && r.people[i].pose[1][2] > 0.6))?.t ?? from
  const calm = (rows: Row[]) => rows.map(r => (!lobby(r.t) ? r : { ...r, people: r.people.map(p => ({ ...p, pose: p.pose.map((q, j) => (j === 5 || j === 6 ? [q[0], Math.max(q[1], p.pose[0][1] + 0.05), q[2]] : q)) as Detection['pose'] })) }))
  const raise = (rows: Row[], who: number, from: number) =>
    rows.map(r => (r.t < from || r.t > from + 3000 ? r : { ...r, people: r.people.map((p, i) => (r.truth[i] !== who ? p : { ...p, pose: p.pose.map((q, j) => (j === 5 ? [p.pose[0][0], p.pose[0][1] - 0.1, 1] : j === 3 ? [q[0], p.pose[1][1] - 0.02, 1] : q)) as Detection['pose'] })) }))
  for (const who of [0, 1]) {
    const at = Math.min(28000, clear(who, 12000))
    const alone = (from: number, to: number, gone: number) => rows.map(r => {
      const keep = r.people.map((_, i) => r.t < from || r.t > to || r.truth[i] !== gone)
      return { ...r, people: r.people.filter((_, i) => keep[i]), truth: r.truth.filter((_, i) => keep[i]) }
    })
    test(`person ${who} plays, the other watches`, raise(calm(rows), who, at), { players: 1, lobby }, [who])
    test(`person ${who} plays, a stranger arrives at 60s`, raise(calm(rows).map(r => (r.t < 60000 ? { ...r, people: r.people.filter((_, i) => r.truth[i] === who), truth: r.truth.filter(w => w === who) } : r)), who, at), { players: 1, lobby }, [who])
    // The hardest: the player is away and a stranger never seen beside them stays in view.
    test(`person ${who} away 60-75s, a stranger there`, raise(calm(alone(60000, 75000, who)).map(r => (r.t < 62000 ? { ...r, people: r.people.filter((_, i) => r.truth[i] === who), truth: r.truth.filter(w => w === who) } : { ...r, people: r.people.filter((_, i) => r.truth[i] >= 0), truth: r.truth.filter(w => w >= 0) })), who, at), { players: 1, lobby }, [who])
  }

  // Someone from another recording walks through close to the camera, hiding who they pass.
  const walkers = others.map(f => ({ rows: JSON.parse(readFileSync(join(dirname(folder), f, 'people.json'), 'utf8')) as Row[], truth: (existsSync(join(dirname(folder), f, 'truth.json')) ? JSON.parse(readFileSync(join(dirname(folder), f, 'truth.json'), 'utf8')) : []) as number[][] }))
  // Same clothes on another day would be the same person: only recordings from another day count.
  const day = (f: string) => (f.startsWith('2026-12-30_1') ? 'morning' : 'night')
  const other = others.findIndex(f => day(f) !== day(basename(folder)))
  for (const who of other >= 0 ? [0, 1] : []) {
    const shots = walkers[other].rows.flatMap((r, k) => r.people.filter((p, i) => walkers[other].truth[k]?.[i] === who && r.people.length === 2 && p.box[3] - p.box[1] > 0.6 && p.pose[1][2] > 0.6))
    const walk = (r: Row, k: number): Row => {
      const into = r.t % 15000
      if (into > 3500 || !shots.length) return r
      const shot = shots[k % shots.length]
      const width = shot.box[2] - shot.box[0]
      const x = -width + (into / 3500) * (1 + width)
      const box: Detection['box'] = [Math.max(0, x), 0.02, Math.min(1, x + width), 1]
      if (box[2] - box[0] < 0.03) return r
      const by = x - shot.box[0]
      const hidden = r.people.map(p => (Math.max(0, Math.min(p.box[2], box[2]) - Math.max(p.box[0], box[0])) / (p.box[2] - p.box[0])) > 0.6)
      return { ...r, people: [...r.people.filter((_, i) => !hidden[i]), { ...shot, box, pose: shot.pose.map(q => [q[0] + by, q[1], q[2]]) as Detection['pose'] }], truth: [...r.truth.filter((_, i) => !hidden[i]), 2] }
    }
    const both = raise(raise(calm(rows), 0, clear(0, 12000)), 1, clear(1, 12000) + 4000)
    const after = both.map((r, k) => (lobby(r.t) ? r : walk(r, k)))
    test(`stranger ${who} walks through every 15s`, after, { lobby })
    test(`the same, 5 frames a second (${who})`, after.filter((_, i) => i % 3 === 0), { lobby })
    // The next song, after one in other clothes. Nobody may be taken for someone by their outfit.
    if (!who) test('next song, in other clothes', both, { lobby, before: walkers[other].rows })
    if (!who) test('next song, same clothes', both, { lobby, before: rows })
  }
}
