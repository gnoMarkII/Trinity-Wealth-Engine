import type { ReactNode } from 'react'
import type { ArenaCheckedDTO, ArenaMoatDTO, ArenaOrderDTO, ArenaRejectedDTO, ArenaReplyDTO, ArenaSaidDTO, ArenaTradeDTO, ArenaBecauseDTO } from '../../../api/types'
import { westernDayTime } from '../../../lib/dateFormat'
import { shortDay } from '../../../lib/yearlyReport'
import Cites from '../Cites'
import { dollars, lookOf, WHY } from '../arenaLabels'
import { about, checkText, MOAT_FROM, MOATS, MUTED, problemTexts, stepName } from './historyLabels'

/** One step on the way to a decision */
export function Step({ title, note, children }: { title: string; note?: ReactNode; children?: ReactNode }) {
  return (
    <li className="relative border-l-2 border-slate-200 pb-7 pl-5 last:border-transparent last:pb-0">
      <span aria-hidden="true" className="absolute -left-[7px] top-1 h-3 w-3 rounded-full border-2 border-white bg-section-accent" />
      <h3 className="text-sm font-bold text-slate-900">{title}</h3>
      {note && <p className={`mt-0.5 ${MUTED}`}>{note}</p>}
      {children && <div className="mt-2 space-y-3">{children}</div>}
    </li>
  )
}

export function More({ title, open, children }: { title: string; open?: boolean; children: ReactNode }) {
  return (
    <details open={open}>
      <summary className="w-fit cursor-pointer py-1 font-semibold text-slate-800">{title}</summary>
      <div className="mt-1.5">{children}</div>
    </details>
  )
}

export type OpenStock = (symbol: string) => void

export function StockButton({ symbol, onStock }: { symbol: string; onStock?: OpenStock | undefined }) {
  if (!onStock) return <strong className="text-slate-900">{symbol}</strong>
  return (
    <button type="button" onClick={() => onStock(symbol)} title={`ดูเรื่องของ ${symbol}`} className="py-0.5 font-bold text-sky-800 underline decoration-sky-300 underline-offset-2 hover:decoration-sky-800">
      {symbol}
    </button>
  )
}

/** What the AI believes keeps competitors away */
export function Moat({ moat }: { moat: ArenaMoatDTO }) {
  const from = moat.sources.map((s) => MOAT_FROM[s]).join(', ')
  return (
    <div>
      <p><strong className="text-sky-800">Moat (ความเห็นของ AI): {MOATS[moat.size]}{from && ` จาก${from}`}</strong> {moat.why}</p>
      <Cites cites={moat.cites} />
    </div>
  )
}

export function Portfolio({ picks, onStock, tag }: { picks: ArenaOrderDTO[]; onStock?: OpenStock; tag?: (symbol: string) => string | null }) {
  return (
    <ul className="grid gap-x-8 gap-y-3 mid:grid-cols-2">
      {picks.map((p) => (
        <li key={p.symbol} className="min-w-0">
          <p className="flex flex-wrap items-baseline gap-x-2">
            <StockButton symbol={p.symbol} onStock={onStock} />
            <strong className="tabular-nums text-slate-900">{p.weight_pct.toFixed(1)}%</strong>
            {tag?.(p.symbol) && <span className="rounded bg-sky-100 px-1.5 text-[11px] font-semibold text-sky-900">{tag(p.symbol)}</span>}
            <span className="min-w-0 truncate text-[11px] text-slate-500">{about(p)}</span>
          </p>
          {p.reason && <p>{p.reason}</p>}
          <Cites cites={p.cites} />
        </li>
      ))}
    </ul>
  )
}

export function Rejected({ answers }: { answers: ArenaRejectedDTO[] }) {
  if (answers.length === 0) return null
  return (
    <More title={answers.every((a) => a.gave_up) ? 'AI ไม่ได้ตอบ' : `คำตอบที่ถูกตีกลับ (${answers.length})`}>
      <ul className="space-y-3">
        {answers.map((a) => (
          <li key={`${a.step}${a.attempt}`} className="rounded-xl bg-amber-50 px-3 py-2 text-amber-950">
            <p className="font-semibold">{stepName(a.step)} {a.gave_up ? 'หมดเวลา ไม่ได้คำตอบ' : `ครั้งที่ ${a.attempt}`} · {westernDayTime(a.answered_at)}</p>
            <ul className="mt-1 list-disc pl-5">{problemTexts(a.problems).map((text) => <li key={text} className="break-words">{text}</li>)}</ul>
            {a.lines.length > 0 && (
              <More title="คำตอบเดิม"><ul className="space-y-1">{a.lines.map((line, i) => <li key={i} className="break-words">{line}</li>)}</ul></More>
            )}
          </li>
        ))}
      </ul>
    </More>
  )
}

export function Comments({ comments, onStock }: { comments: ArenaSaidDTO[]; onStock?: OpenStock }) {
  return (
    <ul className="space-y-2">
      {comments.map((c) => (
        <li key={`${c.contestant}${c.symbol}`}>
          <strong style={{ color: lookOf(c.contestant).ink }}>{lookOf(c.contestant).short}</strong>{' '}
          {onStock && <>เรื่อง <StockButton symbol={c.symbol} onStock={onStock} />{' '}</>}
          <span className={`font-semibold ${c.stance === 'for' ? 'text-emerald-700' : 'text-rose-700'}`}>{c.stance === 'for' ? 'น่าถือ' : 'ไม่น่าถือ'}</span>
          <span className="block">{c.text}</span>
          <Cites cites={c.cites} />
        </li>
      ))}
    </ul>
  )
}

/** What the holder of a stock answered to those who spoke against it */
export function Replies({ replies, onStock }: { replies: ArenaReplyDTO[]; onStock?: OpenStock }) {
  return (
    <ul className="space-y-2">
      {replies.map((r) => (
        <li key={`${r.contestant}${r.symbol}`}>
          {onStock && <><StockButton symbol={r.symbol} onStock={onStock} />{' '}</>}
          ตอบข้อค้านของ <strong style={{ color: lookOf(r.contestant).ink }}>{lookOf(r.contestant).short}</strong>{' '}
          <span className={`font-semibold ${r.convinced ? 'text-rose-700' : 'text-emerald-700'}`}>{r.convinced ? 'รับฟังและลดหุ้น' : 'ยังถือตามเดิม'}</span>
          <span className="block">{r.text}</span>
          <Cites cites={r.cites} />
        </li>
      ))}
    </ul>
  )
}

export function Because({ changes, onStock }: { changes: ArenaBecauseDTO[]; onStock?: OpenStock }) {
  return (
    <ul className="space-y-1">
      {changes.map((b) => (
        <li key={`${b.contestant}${b.symbol}`}>
          {onStock && <><StockButton symbol={b.symbol} onStock={onStock} />{' '}</>}
          เปลี่ยนเพราะความเห็นของ <strong style={{ color: lookOf(b.contestant).ink }}>{lookOf(b.contestant).short}</strong>: {b.why}
        </li>
      ))}
    </ul>
  )
}

export function Trades({ trades, onStock }: { trades: ArenaTradeDTO[]; onStock?: OpenStock }) {
  return (
    <ul className="divide-y divide-edge/60">
      {trades.map((t) => (
        <li key={`${t.day}${t.symbol}${t.why}`} className="flex flex-wrap justify-between gap-x-4 py-1.5 tabular-nums">
          <span>
            {shortDay(t.day)} · <strong className={t.side === 'buy' ? 'text-emerald-700' : 'text-rose-700'}>{t.side === 'buy' ? 'ซื้อ' : 'ขาย'}</strong>{' '}
            <StockButton symbol={t.symbol} onStock={onStock} /> {t.shares.toLocaleString('en-US', { maximumFractionDigits: 2 })} หุ้น ที่ {dollars(t.price, 2)}
          </span>
          <span className={MUTED}>{WHY[t.why]}</span>
          {t.note && <span className="w-full">{t.note}</span>}
        </li>
      ))}
    </ul>
  )
}

/** Every bar a stock had to pass, so a word as well as a mark says which it did */
export function Checks({ stock }: { stock: ArenaCheckedDTO }) {
  if (stock.checks.length === 0) return <p className={MUTED}>รอบนี้ไม่มีข้อมูลใหม่ของหุ้นนี้</p>
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-0.5 tabular-nums">
      {stock.checks.map((c) => (
        <li key={c.name} className={c.passed ? 'text-emerald-800' : 'font-semibold text-rose-700'}>
          <span aria-hidden="true">{c.passed ? '✓' : '✗'}</span><span className="sr-only">{c.passed ? 'ผ่าน' : 'ไม่ผ่าน'}</span> {checkText(c, stock.marks)}
        </li>
      ))}
    </ul>
  )
}
