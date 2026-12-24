import type { ReactNode } from 'react'
import { CalendarIcon, NewspaperIcon, SunIcon } from '../ui/AppIcons'

export type DigestTab = 'daily' | 'weekly' | 'calendar'

const TABS: { key: DigestTab; label: string; icon: ReactNode }[] = [
  { key: 'daily', label: 'Daily Digest', icon: <SunIcon className="hidden h-3.5 w-3.5 text-section-accent sm:block" /> },
  { key: 'weekly', label: 'Weekly Matrix', icon: <NewspaperIcon className="hidden h-3.5 w-3.5 text-section-accent sm:block" /> },
  { key: 'calendar', label: 'ปฏิทิน', icon: <CalendarIcon className="hidden h-3.5 w-3.5 text-section-accent sm:block" /> },
]

export default function DigestTabs({ value, onSelect }: { value: DigestTab; onSelect: (tab: DigestTab) => void }) {
  return (
    <div role="group" aria-label="มุมมอง" className="flex rounded-xl bg-surface-2 p-1 border border-edge backdrop-blur-sm">
      {TABS.map(({ key, label, icon }) => (
        <button
          key={key}
          type="button"
          aria-pressed={value === key}
          onClick={() => onSelect(key)}
          className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-1.5 text-sm font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 sm:px-3.5 ${
            value === key ? 'bg-panel text-teal-800 shadow-sm' : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          {icon}
          <span>{label}</span>
        </button>
      ))}
    </div>
  )
}
