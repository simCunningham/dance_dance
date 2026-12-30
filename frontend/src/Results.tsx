import { useMemo } from 'react'
import { COLORS, type Song } from './api'
import type { Player } from './room'
import { RATINGS, type Tally } from './score'

type Props = { song: Song; names: string[]; members: number[]; tallies: Tally[]; others: Record<string, Player[]>; host: boolean; onHome: () => void; onRestart: () => void }

export default function Results({ song, names, members, tallies, others, host, onHome, onRestart }: Props) {
  const bests = useMemo(
    () =>
      members.map((member, i) => {
        const key = `best:${song.id}:${member}`
        const before = Number(localStorage[key] ?? 0)
        const score = tallies[i]?.score ?? 0
        if (score > before) localStorage[key] = score
        return { before, fresh: score > before }
      }),
    [],
  )
  // On a one-dancer song every player has the same member, so tell them apart by player number.
  // Players can share a member, so add the player number whenever another player has the same one.
  const who = (member: number, i: number) => (names.length === 1 ? `Player ${i + 1}` : members.filter(m => m === member).length > 1 ? `${names[member]} (P${i + 1})` : names[member])
  const board = [
    ...members.map((member, i) => ({ member, name: who(member, i), color: COLORS[i], score: tallies[i]?.score ?? 0 })),
    ...Object.values(others).flat().map(p => ({ ...p, name: names[p.member], color: '#aaa' })),
  ].sort((a, b) => b.score - a.score)

  return (
    <main className="results">
      <nav>
        <button onClick={onHome}>{host ? 'Home' : 'Leave room'}</button>
        <span>{song.title}</span>
        {host ? <button className="primary" onClick={onRestart}>Restart</button> : <small>Waiting for the host</small>}
      </nav>
      <h1>Results</h1>
      <ol className="board">
        {board.map((row, i) => (
          <li key={i}>
            <i style={{ background: row.color }} />
            {row.name}
            <b>{row.score}</b>
          </li>
        ))}
      </ol>
      {tallies.map((tally, i) => (
        <section key={i} style={{ borderColor: COLORS[i] }}>
          <h2 style={{ color: COLORS[i] }}>
            {who(members[i], i)} · {tally.score}
            <small>{bests[i].fresh ? 'New best!' : `Best ${bests[i].before}`}</small>
          </h2>
          <p>
            {RATINGS.map((rating, r) => (
              <span key={r} style={{ color: rating.color }}>{rating.name} {tally.marks.filter(mark => mark === r).length}</span>
            ))}
            <span>Longest combo {tally.best}</span>
          </p>
          <div className="strip">
            {Array.from(tally.marks, (mark, second) => (
              <i key={second} title={`${Math.floor(second / 60)}:${String(second % 60).padStart(2, '0')}`} style={{ background: RATINGS[mark]?.color ?? '#333' }} />
            ))}
          </div>
        </section>
      ))}
    </main>
  )
}
