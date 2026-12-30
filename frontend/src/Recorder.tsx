import { useEffect, useState } from 'react'
import { elapsed, onRecordingChange, recording, startRecording, stopRecording } from './record'

// A small floating Record / Stop and save control, shown on every screen.
export default function Recorder() {
  const [, redraw] = useState(0)
  const [status, setStatus] = useState('')
  useEffect(() => onRecordingChange(() => redraw(n => n + 1)), [])
  useEffect(() => {
    if (!recording()) return
    const id = setInterval(() => redraw(n => n + 1), 500)
    return () => clearInterval(id)
  })
  const time = elapsed()
  return (
    <div className="recorder">
      {recording() ? (
        <button
          className="rec on"
          onClick={() => {
            setStatus('Saving…')
            stopRecording().then(r => setStatus(r ? `Saved ${r.name}` : ''), e => setStatus(e.message))
          }}
        >
          ● {Math.floor(time / 60)}:{String(Math.floor(time % 60)).padStart(2, '0')} Stop and save
        </button>
      ) : (
        <button className="rec" onClick={() => startRecording().then(() => setStatus(''), e => setStatus(e.message))}>
          ● Record camera
        </button>
      )}
      {status && <span>{status}</span>}
    </div>
  )
}
