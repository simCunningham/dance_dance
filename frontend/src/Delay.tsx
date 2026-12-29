import { useState } from 'react'

const read = () => ({ delay: Number(localStorage.getItem('tvDelay')) || 0, auto: localStorage.getItem('tvDelayAuto') !== '0' })

export function useDelay() {
  const [state, setState] = useState(read)
  const save = (delay: number, auto: boolean) => {
    const next = { delay: Math.max(0, Math.min(3, Math.round(delay * 100) / 100)), auto }
    localStorage.setItem('tvDelay', String(next.delay))
    localStorage.setItem('tvDelayAuto', auto ? '1' : '0')
    setState(next)
  }
  return { ...state, save }
}

// Shows the TV delay, which the game measures by itself while you dance. The buttons nudge it
// by hand (which pauses the automatic measuring until Auto is pressed again).
export default function DelayControl({ delay, auto, save }: ReturnType<typeof useDelay>) {
  return (
    <p className="hint delay">
      TV delay {delay.toFixed(2)}s, {auto ? 'measured automatically while you dance' : 'set by hand'}
      <button onClick={() => save(delay - 0.05, false)} aria-label="Less delay">−</button>
      <button onClick={() => save(delay + 0.05, false)} aria-label="More delay">+</button>
      {!auto && <button onClick={() => save(delay, true)}>Auto</button>}
    </p>
  )
}
