import QRCode from 'qrcode'
import { useEffect, useState } from 'react'
import { COLORS, cropOf, joinUrl, videoUrl, type Song } from './api'
import CamView from './CamView'
import DelayControl, { useDelay } from './Delay'
import { fullBody, lockStatus, resetLock } from './pose'
import type { Player } from './room'

type Props = {
  song: Song
  songs: Song[]
  onSong: (id: string) => void
  members: number[]
  setMembers: (members: number[]) => void
  others: Record<string, Player[]>
  code: string
  host: boolean
  busy: boolean
  onStart: () => void
  onJoin: (code: string) => void
}

export default function Lobby({ song, songs, onSong, members, setMembers, others, code, host, busy, onStart, onJoin }: Props) {
  const [active, setActive] = useState(0)
  const [size, setSize] = useState([16, 9])
  const [visible, setVisible] = useState(0)
  const [lock, setLock] = useState({ next: 0, hold: 0, locked: [] as boolean[] })
  const [qr, setQr] = useState('')
  const [typed, setTyped] = useState('')
  const tv = useDelay()
  // Players may share a member, so nobody's pick blocks anyone else's.
  const room = Math.min(4, 9 - Object.values(others).flat().length)
  const ready = members.every(m => m >= 0)
  const url = joinUrl(code)
  const [cx0, cy0, cx1, cy1] = cropOf(song)
  const [w, h] = [size[0] * (cx1 - cx0), size[1] * (cy1 - cy0)]
  const [ox, oy] = [size[0] * cx0, size[1] * cy0]
  const k = song.members?.size ? size[0] / song.members.size[0] : 1
  // A song with one dancer has nobody to choose: every player dances as them.
  const solo = song.names.length === 1

  useEffect(() => {
    if (solo && members.some(m => m !== 0)) setMembers(members.map(() => 0))
  }, [solo, members])

  useEffect(() => {
    QRCode.toDataURL(url, { margin: 1, width: 240 }).then(setQr)
  }, [url])

  const resize = (count: number) => {
    setMembers(Array.from({ length: count }, (_, i) => (solo ? 0 : (members[i] ?? -1))))
    setActive(Math.min(active, count - 1))
  }

  const pick = (member: number) => {
    const next = members.map((m, i) => (i === active ? member : m))
    setMembers(next)
    const open = next.findIndex(m => m < 0)
    if (open >= 0) setActive(open)
  }

  const label = (member: number) => {
    const slots = members.flatMap((m, i) => (m === member ? [i] : []))
    const slot = slots[0] ?? -1
    const mine = slot >= 0
    return { style: mine ? { borderColor: COLORS[slot], color: COLORS[slot] } : undefined, text: song.names[member] + (mine ? ` · ${slots.map(i => `P${i + 1}`).join(' ')}` : '') }
  }

  return (
    <main className="lobby">
      <header>
        <h1>DANCE DANCE</h1>
        <p>{song.title} · {song.artist}</p>
        <div className="chips songs">
          {songs.map(s => (
            <button key={s.id} className={s.id === song.id ? 'on' : ''} disabled={!host && s.id !== song.id} onClick={() => onSong(s.id)}>{s.title}</button>
          ))}
        </div>
        {!host && <p>The host picks the song.</p>}
      </header>
      <section className="pick">
        <h2>{solo ? `Everyone dances as ${song.names[0]}` : 'Pick who you dance as'}</h2>
        <div className="slots">
          {!solo && members.map((member, i) => (
            <button key={i} className={i === active ? 'slot on' : 'slot'} style={{ borderColor: COLORS[i] }} onClick={() => setActive(i)}>
              <b style={{ color: COLORS[i] }}>Player {i + 1}</b>
              {member < 0 ? 'Pick a member' : song.names[member]}
            </button>
          ))}
          <div className="count">
            Players on this camera
            {[1, 2, 3, 4].map(n => (
              <button key={n} className={n === members.length ? 'on' : ''} disabled={n > room} onClick={() => resize(n)}>{n}</button>
            ))}
          </div>
        </div>
        {solo ? (
          <div className="view">
            <div className="frame" style={{ aspectRatio: `${w} / ${h}`, '--ar': w / h } as React.CSSProperties}>
              <video key={song.id} style={{ position: 'absolute', left: `${(-ox / w) * 100}%`, top: `${(-oy / h) * 100}%`, width: `${(size[0] / w) * 100}%`, height: `${(size[1] / h) * 100}%` }} src={`${videoUrl(song.id)}#t=${(song.start ?? 0) + 10}`} muted playsInline disableRemotePlayback preload="metadata" onLoadedMetadata={e => setSize([e.currentTarget.videoWidth, e.currentTarget.videoHeight])} />
            </div>
          </div>
        ) : (
        <>
        <div className="view">
        <div className="frame" style={{ aspectRatio: `${w} / ${h}`, '--ar': w / h } as React.CSSProperties}>
          <video key={song.id} style={{ position: 'absolute', left: `${(-ox / w) * 100}%`, top: `${(-oy / h) * 100}%`, width: `${(size[0] / w) * 100}%`, height: `${(size[1] / h) * 100}%` }} src={`${videoUrl(song.id)}#t=${song.members?.t ?? (song.start ?? 0) + 10}`} muted playsInline disableRemotePlayback preload="metadata" onLoadedMetadata={e => setSize([e.currentTarget.videoWidth, e.currentTarget.videoHeight])} />
          {song.members?.boxes.map(box => box.map(v => v * k)).map(([x0, y0, x1, y1], i) => {
            const { text, ...rest } = label(song.names.indexOf(song.members!.names[i]))
            return (
              <button key={i} {...rest} onClick={() => pick(song.names.indexOf(song.members!.names[i]))} style={{ ...rest.style, left: `${((x0 - ox) / w) * 100}%`, top: `${((y0 - oy) / h) * 100}%`, width: `${((x1 - x0) / w) * 100}%`, height: `${((y1 - y0) / h) * 100}%` }}>
                <span>{text}</span>
              </button>
            )
          })}
        </div>
        </div>
        <div className="chips">
          {song.names.map((_, member) => {
            const { text, ...rest } = label(member)
            return <button key={member} {...rest} onClick={() => pick(member)}>{text}</button>
          })}
        </div>
        </>
        )}
      </section>
      <aside>
        <section className="check">
          <h2>Camera check</h2>
          <CamView players={members.length} claiming onFrame={poses => {
            const count = poses.filter(fullBody).length
            if (count !== visible) setVisible(count)
            const now = lockStatus()
            const hold = Math.round(now.hold * 10) / 10
            if (now.next !== lock.next || hold !== lock.hold || `${now.locked}` !== `${lock.locked}`) setLock({ ...now, hold })
          }} />
          <p className={visible >= members.length ? 'ok' : 'warn'}>
            {visible} of {members.length} {members.length > 1 ? 'players' : 'player'} in full view.{visible < members.length && ' Stand back until your head and feet both show.'}
          </p>
          {lock.next >= 0 && lock.next < members.length ? (
            <p className="lock" style={{ color: COLORS[lock.next] }}>
              Player {lock.next + 1}{members[lock.next] >= 0 ? ` (${song.names[members[lock.next]]})` : ''}: hold a hand above your head to lock in
              <i style={{ width: `${lock.hold * 100}%`, background: COLORS[lock.next] }} />
            </p>
          ) : (
            <p className="lock ok">Everyone is locked in.</p>
          )}
          {lock.locked.some(Boolean) && (
            <p className="lock redo">
              Someone new?
              {lock.locked.map((on, k) => on && <button key={k} style={{ color: COLORS[k] }} onClick={() => resetLock(k)}>Redo player {k + 1}</button>)}
            </p>
          )}
          <DelayControl {...tv} />
        </section>
        <section className="room">
          <div className="join">
            {qr && <img src={qr} alt="Join code" />}
            <div>
              <h2>Room</h2>
              <b>{code}</b>
              <p>Scan to add up to 4 more players per device, 9 total.</p>
            </div>
          </div>
          <a href={url}>{url}</a>
          {location.protocol === 'http:' && <p className="warn">Other devices need the https link for their camera: run npm run dev:lan.</p>}
          {Object.values(others).map((players, i) => (
            <p key={i}>Device {i + 2}: {players.map(p => song.names[p.member]).join(', ') || 'picking'}</p>
          ))}
          <form onSubmit={e => {
            e.preventDefault()
            if (typed.trim()) onJoin(typed.trim().toUpperCase())
          }}>
            <input value={typed} onChange={e => setTyped(e.target.value)} placeholder="Room code" maxLength={8} />
            <button>Join another room</button>
          </form>
        </section>
        {host ? (
          <button className="start" disabled={!ready || busy} onClick={onStart}>{busy ? 'Loading…' : ready ? 'Start' : 'Pick members to start'}</button>
        ) : (
          <p className="start">{ready ? 'Waiting for the host to start' : 'Pick members to join in'}</p>
        )}
      </aside>
    </main>
  )
}
