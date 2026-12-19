import { useState } from 'react'

export function useDelay() {
  const [delay, setState] = useState(() => Number(localStorage.getItem('tvDelay')) || 0)
  const setDelay = (value: number) => {
    const next = Math.round(Math.min(3, Math.max(0, value)) * 10) / 10
    localStorage.setItem('tvDelay', String(next))
    setState(next)
  }
  return [delay, setDelay] as const
}

type Props = { delay: number; setDelay: (value: number) => void; suggested?: number | null }

export default function DelayControl({ delay, setDelay, suggested }: Props) {
  return (
    <div className="delay">
      <span>TV delay</span>
      <button onClick={() => setDelay(delay - 0.1)}>−</button>
      <b>{delay.toFixed(1)}s</b>
      <button onClick={() => setDelay(delay + 0.1)}>+</button>
      {suggested != null && Math.abs(suggested - delay) >= 0.2 && <button onClick={() => setDelay(suggested)}>Use {suggested.toFixed(1)}s</button>}
    </div>
  )
}
