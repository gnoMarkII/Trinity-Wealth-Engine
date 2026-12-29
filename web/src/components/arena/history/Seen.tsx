import type { ArenaEconomyDTO, ArenaEventSeenDTO, ArenaEventStockDTO, ArenaInstructionsDTO, ArenaSeenDTO } from '../../../api/types'
import { longDay, shortDay, signedPct } from '../../../lib/yearlyReport'
import { points } from '../arenaLabels'
import { citeText, PART_KINDS } from '../citeLabels'
import { INSTRUCTIONS, MUTED, REGIMES, SCHOOLS, sectorName, STAGES, TOPICS, valueName } from './historyLabels'
import { More } from './parts'

export function Economy({ economy }: { economy: ArenaEconomyDTO }) {
  return (
    <>
      {economy.regimes.length > 0 && (
        <p className="tabular-nums">
          <strong>โอกาสของแต่ละสภาวะ:</strong>{' '}
          {[...economy.regimes].sort((a, b) => b.pct - a.pct).map((r) => `${REGIMES[r.name] ?? r.name} ${r.pct.toFixed(0)}%`).join(' · ')}
        </p>
      )}
      {economy.risks.length > 0 && <div><strong>ความเสี่ยงหลัก:</strong><ul className="list-disc pl-5">{economy.risks.map((r) => <li key={r}>{r}</li>)}</ul></div>}
      <More title={`ตัวเลขเศรษฐกิจ (${economy.numbers.length})`}>
        <ul className="grid gap-x-8 gap-y-1 tabular-nums mid:grid-cols-2">
          {economy.numbers.map((n) => <li key={n.name}>{citeText(n)} <span className="text-slate-500">({shortDay(n.day)})</span></li>)}
        </ul>
      </More>
      {economy.sectors.length > 0 && (
        <More title={`กลุ่มหุ้นเทียบ S&P 500${economy.sectors_on ? ` ถึง ${shortDay(economy.sectors_on)}` : ''}`}>
          <ul className="grid gap-x-8 gap-y-1 tabular-nums mid:grid-cols-2">
            {economy.sectors.map((s) => (
              <li key={s.sector}>{sectorName(s.sector)}: {s.stage ? (STAGES[s.stage] ?? s.stage) : 'ไม่มีข้อมูล'} · 1 เดือน {points(s.excess_1m_pts)} · 3 เดือน {points(s.excess_3m_pts)}</li>
            ))}
          </ul>
        </More>
      )}
      {economy.ahead.length > 0 && (
        <More title={`เหตุการณ์ที่รู้ล่วงหน้า (${economy.ahead.length})`}>
          <ul>{economy.ahead.map((e) => <li key={`${e.day}${e.title}`}>{shortDay(e.day)} {e.title}</li>)}</ul>
        </More>
      )}
    </>
  )
}

export function Values({ values }: { values: ArenaSeenDTO['values'] }) {
  return (
    <ul className="grid gap-x-8 gap-y-1 tabular-nums mid:grid-cols-2">
      {values.map((v) => <li key={v.name}>{v.value == null ? `${valueName(v.name)}: ${v.note ?? 'ไม่มีข้อมูล'}` : citeText({ name: v.name, value: v.value })}</li>)}
    </ul>
  )
}

function Headlines({ headlines }: { headlines: ArenaEventStockDTO['headlines'] }) {
  return (
    <div>
      <strong>หัวข้อข่าวที่เห็น:</strong>
      <ul className="list-disc pl-5">{headlines.map((h) => <li key={`${h.day}${h.title}`} className="break-words">{shortDay(h.day)} {h.title}</li>)}</ul>
    </div>
  )
}

export function Seen({ data }: { data: ArenaSeenDTO }) {
  return (
    <>
      {(data.industry || data.business) && (
        <More title={`ธุรกิจ${data.industry ? `: ${data.industry}` : ''}`}><p lang="en" className="break-words">{data.business ?? 'ไม่มีคำอธิบายบริษัท'}</p></More>
      )}
      {data.revenue_parts.length > 0 && (
        <More title={`รายได้มาจากไหน${data.revenue_year ? ` ปีบัญชีถึง ${longDay(data.revenue_year)}` : ''}`}>
          <div className="space-y-2">
            {Object.entries(PART_KINDS).map(([kind, title]) => {
              const parts = data.revenue_parts.filter((p) => p.name.startsWith(`${kind}_pct.`))
              return parts.length > 0 && (
                <div key={kind}>
                  <strong>แบ่งตาม{title}</strong>
                  <ul className="grid gap-x-8 tabular-nums mid:grid-cols-2">
                    {parts.map((p) => {
                      const name = p.name.slice(kind.length + 5)
                      return <li key={name} className="break-words">{name === 'other or not split' ? 'อื่น ๆ หรือไม่ได้แยกไว้' : name} {p.value?.toFixed(1)}%</li>
                    })}
                  </ul>
                </div>
              )
            })}
          </div>
        </More>
      )}
      {data.next_earnings && <p><strong>คาดว่าประกาศงบครั้งถัดไป:</strong> {longDay(data.next_earnings)}</p>}
      {data.headlines && data.headlines.length > 0 && <Headlines headlines={data.headlines} />}
      {data.warnings.length > 0 && <div><strong>คำเตือน:</strong><ul className="list-disc pl-5">{data.warnings.map((w) => <li key={w}>{w}</li>)}</ul></div>}
      <More title={`ตัวเลขที่เห็น (${data.values.length})`}><Values values={data.values} /></More>
      {data.topics.map((t) => <More key={t.topic} title={`เปิดอ่านเพิ่ม: ${TOPICS[t.topic] ?? t.topic}`}><Values values={t.values} /></More>)}
    </>
  )
}

function EventStock({ stock }: { stock: ArenaEventStockDTO }) {
  const { data, headlines, talked_about: talk, earlier_reports: earlier } = stock
  const line = [
    stock.weight_pct == null ? 'ไม่ได้ถือ' : `ถือ ${stock.weight_pct.toFixed(1)}%`,
    stock.since_round_pct != null && `ตั้งแต่ต้นรอบ ${signedPct(stock.since_round_pct)}`,
  ].filter(Boolean).join(' · ')
  if (!data && headlines.length === 0) return <p className="tabular-nums"><strong>{stock.symbol}</strong> {line}</p>
  return (
    <More title={`${stock.symbol} · ${line}`}>
      <div className="space-y-2 pl-3">
        {headlines.length > 0 && (
          <Headlines headlines={headlines} />
        )}
        {talk && <p>ถูกพูดถึงในโซเชียลเป็นอันดับ {talk.rank} ({talk.mentions.toLocaleString('en-US')} ครั้ง)</p>}
        {earlier.length > 0 && <div><strong>หลังประกาศงบครั้งก่อน ๆ:</strong><Values values={earlier} /></div>}
        {data && <Seen data={data} />}
      </div>
    </More>
  )
}

/** What an AI had before it when it answered an event */
export function EventSeen({ seen }: { seen: ArenaEventSeenDTO }) {
  return (
    <More title="ข้อมูลที่เห็นตอนตอบ">
      <div className="space-y-3 border-l-2 border-slate-200 pl-3">
        <p className="tabular-nums">เงินสด {seen.cash_pct.toFixed(1)}% · ปรับพอร์ตได้ไม่เกิน {seen.may_change_pct.toFixed(1)}% · ตอบได้ {seen.answers_left} ครั้งรวมครั้งนี้</p>
        {seen.economy && <More title="เศรษฐกิจ"><div className="space-y-3 pl-3"><Economy economy={seen.economy} /></div></More>}
        <More title={`หุ้น (${seen.stocks.length})`}><div className="pl-3">{seen.stocks.map((s) => <EventStock key={s.symbol} stock={s} />)}</div></More>
      </div>
    </More>
  )
}

/** The words an AI is given with its data, as they were sent */
export function Instructions({ instructions, who }: { instructions: ArenaInstructionsDTO; who: string }) {
  return (
    <More title="คำสั่งที่ให้ AI รายนี้">
      <div className="space-y-2 border-l-2 border-slate-200 pl-3">
        {SCHOOLS[who] && <p><strong>แนวคิดโดยย่อ:</strong> {SCHOOLS[who]}</p>}
        <p className={MUTED}>ข้อความจริงเป็นภาษาอังกฤษ ใช้ชุดเดียวกันทั้งฤดูกาล · รุ่น AI {instructions.model}</p>
        {instructions.parts.map((p) => (
          <More key={p.name} title={INSTRUCTIONS[p.name]}><p lang="en" className="whitespace-pre-wrap break-words rounded-xl bg-slate-50 px-3 py-2">{p.text}</p></More>
        ))}
      </div>
    </More>
  )
}
