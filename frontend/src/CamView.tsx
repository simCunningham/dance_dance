import { useEffect, useRef, useState } from 'react'
import { COLORS, drawPose, type Pose } from './api'
import { getCamera, track } from './pose'

type Props = { players: number; claiming?: boolean; onFrame?: (poses: (Pose | null)[], aspect: number) => void }

export default function CamView({ players, claiming = false, onFrame }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const frame = useRef(onFrame)
  const [status, setStatus] = useState('Starting camera…')
  frame.current = onFrame

  useEffect(() => {
    let raf = 0
    let last = -1
    let busy = false
    let stopped = false
    let video: HTMLVideoElement | undefined
    let poses: (Pose | null)[] = Array(players).fill(null)
    // The picture being looked at. It is shown together with its poses, so figures fit the people.
    const picture = document.createElement('canvas')
    getCamera().then(
      v => {
        video = v
        if (!stopped) setStatus('Loading player tracking…')
      },
      () => !stopped && setStatus('Camera unavailable. Allow camera access and reload.'),
    )
    const look = async (video: HTMLVideoElement) => {
      busy = true
      last = video.currentTime
      if (picture.width !== video.videoWidth || picture.height !== video.videoHeight) Object.assign(picture, { width: video.videoWidth, height: video.videoHeight })
      picture.getContext('2d')!.drawImage(video, 0, 0)
      try {
        const next = await track(picture, players, claiming)
        if (stopped) return
        poses = next
        setStatus('')
      } catch (error) {
        if (stopped) return
        poses = Array(players).fill(null)
        setStatus(`Player tracking stopped: ${(error as Error).message}. Trying again…`)
        await new Promise(done => setTimeout(done, 1000))
      }
      busy = false
      const c = canvas.current
      if (!c || stopped) return
      if (c.width !== picture.width || c.height !== picture.height) Object.assign(c, { width: picture.width, height: picture.height })
      const ctx = c.getContext('2d')!
      ctx.save()
      ctx.scale(-1, 1)
      ctx.drawImage(picture, -c.width, 0)
      ctx.restore()
      ctx.lineWidth = c.width / 100
      poses.forEach((pose, i) => pose && drawPose(ctx, pose, c.width, c.height, COLORS[i]))
    }
    const tick = () => {
      raf = requestAnimationFrame(tick)
      if (video?.videoWidth && !busy && video.currentTime !== last) look(video)
      frame.current?.(poses, video?.videoWidth ? video.videoWidth / video.videoHeight : 1)
    }
    tick()
    return () => {
      stopped = true
      cancelAnimationFrame(raf)
    }
  }, [players, claiming])

  return (
    <div className="cam">
      <canvas ref={canvas} />
      {status && <p>{status}</p>}
    </div>
  )
}
