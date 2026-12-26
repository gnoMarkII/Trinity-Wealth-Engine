const money = (value: number) =>
  value.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })

export default function AvailableCash({ usd, thb }: { usd: number; thb: number }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 rounded-xl bg-slate-50 border border-slate-200/80 px-3 py-2 text-xs">
      <span className="font-semibold text-slate-600 flex items-center gap-1.5">
        <span>💵</span> เงินสดคงเหลือ:
      </span>
      <div className="flex items-center gap-2 whitespace-nowrap font-mono font-bold">
        <span className={usd > 0 ? 'text-emerald-700' : 'text-slate-500'}>${money(usd)} USD</span>
        <span className="text-slate-300">|</span>
        <span className={thb > 0 ? 'text-emerald-700' : 'text-slate-500'}>฿{money(thb)} THB</span>
      </div>
    </div>
  )
}
