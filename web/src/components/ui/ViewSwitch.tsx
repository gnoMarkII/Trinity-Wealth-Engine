interface Props<K extends string> {
  /** What is chosen, for screen readers. */
  label: string
  options: readonly { key: K; label: string }[]
  value: K
  onChange: (key: K) => void
}

/** Small buttons that choose what one card shows. */
export default function ViewSwitch<K extends string>({ label, options, value, onChange }: Props<K>) {
  return (
    <div role="group" aria-label={label} className="flex w-fit items-center rounded-xl border border-sky-100 bg-surface p-1">
      {options.map((option) => (
        <button
          key={option.key}
          type="button"
          aria-pressed={value === option.key}
          onClick={() => onChange(option.key)}
          className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors ${
            value === option.key ? 'bg-flow-blue text-white shadow-sm' : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          {option.label}
        </button>
      ))}
    </div>
  )
}
