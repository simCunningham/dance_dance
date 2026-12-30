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

// The head as an oval around the ears (joints 19 and 20), tilted the way the neck leans.
// Side on, one ear is hidden, so it goes by whichever of the nose and ears can be seen.
// Its size comes from the torso, or the ears when the dancer bends and the torso looks short.
export function headOf(pose: Pose, w: number, h: number, min = 0.5) {
  const both = pose.length > 20 && pose[19][2] >= min && pose[20][2] >= min
  const seen = both ? [19, 20] : [0, 19, 20].filter(j => pose[j]?.[2] >= min)
  if (!seen.length || pose[1][2] < min || pose[2][2] < min) return null
  const mid = (...joints: number[]) => [0, 1].map(k => (joints.reduce((sum, j) => sum + pose[j][k], 0) / joints.length) * (k ? h : w))
  const neck = mid(1, 2)
  const [x, y] = mid(...seen)
  const ears = both ? Math.hypot((pose[19][0] - pose[20][0]) * w, (pose[19][1] - pose[20][1]) * h) : 0
  const hips = mid(7, 8)
  const torso = pose[7][2] < min || pose[8][2] < min ? 0 : Math.hypot(neck[0] - hips[0], neck[1] - hips[1])
  const r = Math.max(torso * 0.22, ears * 0.65) || Math.hypot(x - neck[0], y - neck[1]) * 0.6
  return { x, y, r, neck, angle: Math.atan2(y - neck[1], x - neck[0]) }
}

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
  const head = headOf(pose, w, h, min)
  if (head) {
    const { x, y, r, neck, angle } = head
    const long = r * 1.15
    ctx.beginPath()
    if (Math.hypot(x - neck[0], y - neck[1]) > long) {
      ctx.moveTo(neck[0], neck[1])
      ctx.lineTo(x - Math.cos(angle) * long, y - Math.sin(angle) * long)
    }
    ctx.stroke()
    // Only a light tint inside, so faces still show through.
    ctx.beginPath()
    ctx.ellipse(x, y, long, r * 0.9, angle, 0, Math.PI * 2)
    ctx.save()
    ctx.fillStyle = color
    ctx.globalAlpha *= 0.2
    ctx.fill()
    ctx.restore()
    ctx.stroke()
  }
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
