// Records the camera, plus what the tracker saw each frame and what happened in the game, and
// saves both to the recordings folder on this machine, so player tracking can be replayed and
// tested against real sessions.
import { getCamera } from './pose'

type Entry = { t: number; [key: string]: unknown }

let recorder: MediaRecorder | undefined
let chunks: Blob[] = []
let start = 0
let entries: Entry[] = []
const listeners = new Set<() => void>()

export const recording = () => !!recorder
export const elapsed = () => (recorder ? (performance.now() - start) / 1000 : 0)
export const onRecordingChange = (fn: () => void) => (listeners.add(fn), () => void listeners.delete(fn))
const changed = () => listeners.forEach(fn => fn())

// Called by the tracker and the game: a timestamped note in the log while recording.
export function note(kind: string, data: Record<string, unknown>) {
  if (!recorder) return
  entries.push({ t: Math.round(performance.now() - start), kind, ...data })
}

export async function startRecording() {
  if (recorder) return
  const video = await getCamera()
  const stream = video.srcObject as MediaStream
  const type = ['video/webm;codecs=vp9', 'video/webm', 'video/mp4'].find(t => MediaRecorder.isTypeSupported(t))
  recorder = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 6_000_000 })
  chunks = []
  entries = []
  recorder.ondataavailable = e => e.data.size && chunks.push(e.data)
  recorder.start(1000)
  start = performance.now()
  note('start', { width: video.videoWidth, height: video.videoHeight, mime: recorder.mimeType })
  changed()
}

export async function stopRecording() {
  const active = recorder
  if (!active) return null
  note('stop', {})
  const log = entries
  await new Promise<void>(done => {
    active.onstop = () => done()
    active.stop()
  })
  recorder = undefined
  changed()
  const form = new FormData()
  form.append('video', new Blob(chunks, { type: active.mimeType }), 'camera')
  form.append('log', new Blob([JSON.stringify(log)], { type: 'application/json' }), 'log.json')
  const response = await fetch('/api/recordings', { method: 'POST', body: form })
  if (!response.ok) throw new Error(`Saving failed: ${response.status}`)
  return (await response.json()) as { name: string; path: string }
}
