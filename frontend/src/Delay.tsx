import { useState } from 'react'

export function useDelay() {
  const [delay, setState] = useState(() => Number(localStorage.getItem('tvDelay')) || 0)
  const setDelay = (value: number) => {
    localStorage.setItem('tvDelay', String(value))
    setState(value)
  }
  return [delay, setDelay] as const
}

export default function DelayControl({ delay }: { delay: number }) {
  return (
    <p className="hint">
      TV delay {delay.toFixed(1)}s, measured automatically while you dance
    </p>
  )
}
