export type Point = [number, number, number]
export type Pose = Point[]
export type Song = { id: string; status?: string; title: string; artist?: string; names: string[]; crop?: number[]; start?: number; end?: number; members?: { t: number; boxes: number[][]; names: string[]; size?: number[] } }
export type Moves = { aspect: number; min_visibility: number; t: number[]; e: boolean[][]; dancers: number[]; d: Pose[][] }

declare const __LAN__: string

export const COLORS = ['#ff3d9a', '#22d3ee', '#ffd23f', '#8b7bff']
export const BONES = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6], [1, 7], [2, 8], [7, 8], [7, 9], [9, 11], [8, 10], [10, 12]]

const json = (path: string) => fetch(`/api/songs${path}`).then(r => (r.ok ? r.json() : Promise.reject(new Error(r.statusText))))

export const cropOf = (song: Song) => song.crop ?? [0, 0, 1, 1]

export const videoUrl = (song: string) => `/api/songs/${song}/video`
export const getSongs = (): Promise<Song[]> => json('').then((songs: Song[]) => songs.filter(s => s.status === 'ready' && s.names?.length))
export const getMoves = (song: string, dancers: number[]): Promise<Moves> => json(`/${song}/moves?dancers=${dancers.join(',')}`)
export const joinUrl = (code: string) =>
  `${['localhost', '127.0.0.1'].includes(location.hostname) && __LAN__ ? `${location.protocol}//${__LAN__}:${location.port}` : location.origin}/?room=${code}`

export function drawPose(ctx: CanvasRenderingContext2D, pose: Pose, w: number, h: number, color: string, min = 0.5) {
  ctx.strokeStyle = color
  ctx.lineCap = 'round'
  ctx.beginPath()
  for (const [a, b] of BONES) {
    if (pose[a][2] < min || pose[b][2] < min) continue
    ctx.moveTo(pose[a][0] * w, pose[a][1] * h)
    ctx.lineTo(pose[b][0] * w, pose[b][1] * h)
  }
  ctx.stroke()
  if (pose.length < 19) return
  // Joints 13 to 18 are each hand's pinky, index finger and thumb, around the wrists (5 and 6).
  // Hands are drawn finer and filled in, so they read as hands rather than more limbs.
  ctx.save()
  ctx.lineWidth /= 2
  ctx.fillStyle = color
  for (const [wrist, pinky, index, thumb] of [[5, 13, 15, 17], [6, 14, 16, 18]]) {
    if ([wrist, pinky, index].some(j => pose[j][2] < min)) continue
    ctx.beginPath()
    ctx.moveTo(pose[wrist][0] * w, pose[wrist][1] * h)
    ctx.lineTo(pose[pinky][0] * w, pose[pinky][1] * h)
    ctx.lineTo(pose[index][0] * w, pose[index][1] * h)
    ctx.closePath()
    ctx.globalAlpha *= 0.6
    ctx.fill()
    ctx.globalAlpha /= 0.6
    ctx.stroke()
    if (pose[thumb][2] >= min) {
      ctx.beginPath()
      ctx.moveTo(pose[wrist][0] * w, pose[wrist][1] * h)
      ctx.lineTo(pose[thumb][0] * w, pose[thumb][1] * h)
      ctx.stroke()
    }
  }
  ctx.restore()
}
