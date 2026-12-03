import { useEffect, useRef, useState } from 'react'
import { dateLabel, money, type Day } from './research'

const bounds = { left: 64, right: 18, top: 12, bottom: 28 }

export function EquityChart({ days, currency }: { days: Day[]; currency: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [recent, setRecent] = useState(false)
  const [active, setActive] = useState<number | null>(null)
  const shown = recent ? days.slice(-3) : days
  const current = shown[active ?? shown.length - 1]

  useEffect(() => {
    const element = canvas.current
    if (!element || !shown.length) return
    function draw() {
      if (!element) return
      const width = element.clientWidth
      const height = element.clientHeight
      const ratio = window.devicePixelRatio || 1
      element.width = width * ratio
      element.height = height * ratio
      const ctx = element.getContext('2d')
      if (!ctx) return
      ctx.scale(ratio, ratio)
      const { left, right, top, bottom } = bounds
      const plotWidth = Math.max(1, width - left - right)
      const plotHeight = height - top - bottom
      const values = shown.flatMap(day => [day.nav, day.benchmark_nav])
      const min = Math.min(...values)
      const max = Math.max(...values)
      const buffer = Math.max((max - min) * 0.12, 1)
      const floor = min - buffer
      const span = max - min + 2 * buffer
      const x = (index: number) => left + index * plotWidth / Math.max(1, shown.length - 1)
      const y = (value: number) => top + (1 - (value - floor) / span) * plotHeight

      ctx.font = '11px ui-monospace, monospace'
      ctx.textBaseline = 'middle'
      for (let row = 0; row < 5; row += 1) {
        const level = top + row * plotHeight / 4
        ctx.strokeStyle = '#30383b'
        ctx.fillStyle = '#a8b3b3'
        ctx.beginPath()
        ctx.moveTo(left, level)
        ctx.lineTo(width - right, level)
        ctx.stroke()
        const value = floor + span * (1 - row / 4)
        ctx.fillText(Math.abs(value) >= 1000 ? (value / 1000).toFixed(1) + 'k' : value.toFixed(0), 4, level)
      }
      const count = Math.min(width < 470 ? 3 : 6, shown.length)
      for (let tick = 0; tick < count; tick += 1) {
        const index = Math.round(tick * (shown.length - 1) / Math.max(1, count - 1))
        const label = dateLabel(shown[index].session)
        const textWidth = ctx.measureText(label).width
        ctx.fillText(label, Math.min(width - textWidth - 2, Math.max(left, x(index) - textWidth / 2)), height - 9)
      }

      const line = (key: 'nav' | 'benchmark_nav', color: string, fill: boolean) => {
        ctx.beginPath()
        shown.forEach((day, index) => index ? ctx.lineTo(x(index), y(day[key])) : ctx.moveTo(x(index), y(day[key])))
        ctx.strokeStyle = color
        ctx.lineWidth = 2
        ctx.setLineDash(fill ? [] : [5, 5])
        ctx.stroke()
        ctx.setLineDash([])
        if (fill) {
          ctx.lineTo(x(shown.length - 1), top + plotHeight)
          ctx.lineTo(left, top + plotHeight)
          ctx.closePath()
          const gradient = ctx.createLinearGradient(0, top, 0, top + plotHeight)
          gradient.addColorStop(0, '#a4e8cc33')
          gradient.addColorStop(1, '#a4e8cc02')
          ctx.fillStyle = gradient
          ctx.fill()
        }
      }
      line('benchmark_nav', '#a9a3f5', false)
      line('nav', '#a4e8cc', true)
      if (active != null && shown[active]) {
        const point = x(active)
        ctx.strokeStyle = '#899795'
        ctx.lineWidth = 1
        ctx.beginPath()
        ctx.moveTo(point, top)
        ctx.lineTo(point, top + plotHeight)
        ctx.stroke()
        for (const [value, color] of [[shown[active].nav, '#a4e8cc'], [shown[active].benchmark_nav, '#a9a3f5']] as const) {
          ctx.fillStyle = color
          ctx.beginPath()
          ctx.arc(point, y(value), 4, 0, Math.PI * 2)
          ctx.fill()
        }
      }
    }
    draw()
    const resize = new ResizeObserver(draw)
    resize.observe(element)
    return () => resize.disconnect()
  }, [shown, active])

  return <>
    <div className="chart-controls">
      <div className="legend"><span>Strategy</span><span>Benchmark</span></div>
      <div className="segments">
        <button type="button" aria-pressed={!recent} onClick={() => { setRecent(false); setActive(null) }}>Full run</button>
        <button type="button" aria-pressed={recent} onClick={() => { setRecent(true); setActive(null) }}>Last 3</button>
      </div>
    </div>
    <canvas ref={canvas} className="chart" aria-label="Strategy and benchmark net asset value" role="img"
      onPointerMove={event => {
        const box = event.currentTarget.getBoundingClientRect()
        const position = (event.clientX - box.left - bounds.left) / Math.max(1, box.width - bounds.left - bounds.right)
        setActive(Math.max(0, Math.min(shown.length - 1, Math.round(position * (shown.length - 1)))))
      }}
      onPointerLeave={() => setActive(null)} />
    {current && <div className="chart-readout">
      <label>Session <select value={current.session} onChange={event => setActive(shown.findIndex(day => day.session === event.target.value))}>
        {shown.map(day => <option key={day.session}>{day.session}</option>)}
      </select></label>
      <span>Strategy <b>{money(current.nav, currency)}</b></span>
      <span>Benchmark <b>{money(current.benchmark_nav, currency)}</b></span>
    </div>}
  </>
}
