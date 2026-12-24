import { useRef, type KeyboardEvent } from 'react'
import { useSearchParams } from 'react-router-dom'
import AiQualityPanel from '../components/system/AiQualityPanel'
import DataSourcesPanel from '../components/system/DataSourcesPanel'

const TABS = [
  { id: 'data', label: 'แหล่งข้อมูล' },
  { id: 'ai', label: 'คุณภาพงาน AI' },
] as const

export default function SystemStatus() {
  const [params, setParams] = useSearchParams()
  const active = params.get('tab') === 'ai' ? 1 : 0
  const tabs = useRef<(HTMLButtonElement | null)[]>([])

  const select = (index: number) => setParams(index === 1 ? { tab: 'ai' } : {}, { replace: true })
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
    event.preventDefault()
    const other = 1 - active // two tabs, so both arrows lead to the other one
    select(other)
    tabs.current[other]?.focus()
  }

  return (
    <div className="space-y-5">
      <h1 className="text-xl font-bold text-slate-900">สถานะระบบ</h1>
      <div role="tablist" aria-label="สถานะระบบ" className="flex w-fit rounded-xl border border-sky-200 bg-sky-50/70 p-1">
        {TABS.map(({ id, label }, index) => (
          <button
            key={id}
            ref={(element) => { tabs.current[index] = element }}
            id={`system-tab-${id}`}
            type="button"
            role="tab"
            aria-selected={active === index}
            aria-controls="system-panel"
            tabIndex={active === index ? 0 : -1}
            onClick={() => select(index)}
            onKeyDown={onKeyDown}
            className={`rounded-lg px-4 py-2 text-sm font-bold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
              active === index ? 'bg-white text-flow-blue shadow-sm' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            {label}
          </button>
        ))}
      </div>
      <div role="tabpanel" id="system-panel" aria-labelledby={`system-tab-${TABS[active].id}`}>
        {active === 1 ? <AiQualityPanel /> : <DataSourcesPanel />}
      </div>
    </div>
  )
}
