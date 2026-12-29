import type { CompanyProfileDTO } from '../../api/types'
import { longDay } from '../../lib/yearlyReport'

type Past = NonNullable<CompanyProfileDTO['advantage']>

const LEVELS: Record<Past['level'], string> = {
  clear: 'เห็นชัดในตัวเลข', some: 'เห็นบ้างในตัวเลข', not_seen: 'ไม่เห็นในตัวเลข', few_years: 'ข้อมูลไม่พอ', no_measure: 'วิธีนี้ใช้ไม่ได้',
}
/** Of the companies that had the level by the end of 2019, how many had a high return in 2021-2025. Measured on
 * 2026-12-29 with 300 random US stocks, 136 of which could be followed; measure again when the rule changes. */
const HELD = { clear: [22, 34], some: [7, 23], not_seen: [15, 79] } as const
const ORIGINS: Record<NonNullable<Past['opinion']>['origins'][number], string> = {
  brand: 'แบรนด์', switching: 'ลูกค้าย้ายยาก', network: 'ยิ่งคนใช้เยอะยิ่งดี', cost: 'ต้นทุนต่ำกว่า', licence: 'สิทธิบัตรหรือใบอนุญาต',
}
const AGREES = { clear: 'ตัวเลขไปทางเดียวกัน', some: 'ตัวเลขยืนยันได้บางส่วน', not_seen: 'ตัวเลขยังไม่ยืนยัน' } as const
const HEIGHT = 72 // of the bars, in pixels
const percent = (value: number, digits = 0) => `${value < 0 && Number(value.toFixed(digits)) !== 0 ? '−' : ''}${Math.abs(value).toFixed(digits)}%`

/** One bar for each year against the line of a high return. */
function Bars({ past }: { past: Past }) {
  const top = Math.max(past.high_pct * 1.5, ...past.years.map((y) => y.return_pct))
  const bottom = Math.min(0, ...past.years.map((y) => y.return_pct))
  const px = (value: number) => (value / (top - bottom)) * HEIGHT
  const zero = px(-bottom) // above the lower edge
  return (
    <div className="relative mt-4 max-w-2xl">
      <ul aria-label="ผลตอบแทนต่อเงินทุนรายปี" className="flex gap-1 sm:gap-2">
        {past.years.map((y) => {
          // 14.6 must not read as the 15 it did not reach
          const digits = y.return_pct < past.high_pct && Math.round(y.return_pct) >= past.high_pct ? 1 : 0
          const size = Math.max(1.5, Math.abs(px(y.return_pct)))
          return (
            <li key={y.end} className="min-w-0 flex-1 text-center tabular-nums">
              <div className="relative" style={{ height: HEIGHT + 32 }}>
                <span
                  aria-hidden="true"
                  className={`absolute inset-x-0 mx-auto max-w-10 rounded-sm ${y.return_pct < 0 ? 'bg-rose-500' : y.return_pct >= past.high_pct ? 'bg-emerald-600' : 'bg-slate-400'}`}
                  style={{ height: size, bottom: 16 + (y.return_pct < 0 ? zero - size : zero) }}
                />
                <span className="absolute inset-x-0 z-10 text-[11px] text-slate-900 [text-shadow:0_0_3px_white,0_0_3px_white,0_0_3px_white]" style={{ bottom: 16 + (y.return_pct < 0 ? zero - size - 16 : zero + size) }}>
                  {percent(y.return_pct, digits)}
                </span>
              </div>
              <span className="block text-[11px] text-slate-600">{y.fiscal_year}</span>
            </li>
          )
        })}
      </ul>
      <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 border-t border-dashed border-slate-500" style={{ top: 16 + HEIGHT - zero - px(past.high_pct) }} />
    </div>
  )
}

/** The AI never sees the figures, so they are set against its opinion here. */
function Opinion({ past, level }: { past: Past; level: keyof typeof AGREES }) {
  const { origins, reason_th } = past.opinion!
  return (
    <section aria-labelledby="advantage-opinion-title" className="mt-4 rounded-xl border border-edge bg-surface-2 p-3.5 text-sm text-slate-800">
      <h5 id="advantage-opinion-title" className="text-xs font-semibold text-slate-600">ความเห็นของ AI: อาจได้เปรียบจากอะไร</h5>
      {origins.length > 0 ? (
        <>
          <p className="mt-1 font-semibold text-slate-900">{origins.map((o) => ORIGINS[o]).join(' · ')}</p>
          <p className="mt-1">{reason_th}</p>
          <p className="mt-1.5">
            <strong>{AGREES[level]}</strong>: ผลตอบแทนถึง {percent(past.high_pct)} ใน {past.high_years} จาก {past.years.length} ปี
            {past.margin_middle_pct != null && ` และกำไรดำเนินงานต่อรายได้ปีกลาง ๆ ${percent(past.margin_middle_pct, 1)}`}
          </p>
        </>
      ) : (
        <p className="mt-1">AI ระบุที่มาจากคำอธิบายของบริษัทไม่ได้ชัดเจน ไม่ได้แปลว่าไม่มี</p>
      )}
      <p className="mt-1.5 text-xs text-slate-600">AI อ่านเฉพาะคำอธิบายที่บริษัทเขียนเอง ไม่เห็นตัวเลขข้างบน อาจผิดได้ และไม่มีผลต่อระดับ</p>
    </section>
  )
}

/** What the past says about an advantage over competitors. A level and never a score, because there is no agreed way to count it. */
export function Advantage({ past }: { past: Past }) {
  const last = past.years.at(-1)
  const held = past.level === 'few_years' || past.level === 'no_measure' ? null : HELD[past.level]
  return (
    <section aria-labelledby="advantage-title" className="mt-5 border-t border-edge/70 pt-4">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <h4 id="advantage-title" className="text-sm font-bold text-slate-900">ความได้เปรียบในการแข่งขัน</h4>
        <span className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${past.level === 'clear' ? 'border-emerald-300 bg-emerald-50 text-emerald-800' : 'border-slate-300 bg-slate-50 text-slate-700'}`}>
          {LEVELS[past.level]}
        </span>
      </div>
      {past.level === 'few_years' && <p className="mt-2 text-sm text-slate-700">มีงบรายปีที่ใช้ได้ไม่ถึง 7 ปี จึงยังบอกไม่ได้ว่าทำได้ดีต่อเนื่องไหม</p>}
      {past.level === 'no_measure' && <p className="mt-2 text-sm text-slate-700">งบของบริษัทนี้ไม่มีรายการที่ต้องใช้คำนวณ ซึ่งพบบ่อยในธนาคารและประกัน</p>}
      {held && last && (
        <>
          <p className="mt-2 text-sm text-slate-800">
            ผลตอบแทนต่อเงินทุนถึง {percent(past.high_pct)} ใน <strong>{past.high_years} จาก {past.years.length} ปี</strong>
            <span className="text-xs text-slate-600"> · เส้นประคือ {percent(past.high_pct)} · ข้อมูลถึงปีบัญชี {last.fiscal_year} (สิ้นสุด {longDay(last.end)})</span>
          </p>
          {past.is_falling && <p className="mt-1 text-sm font-semibold text-amber-800">3 ปีล่าสุดลดลงมากจากช่วงก่อนหน้า</p>}
          {past.is_estimate && <p className="mt-1 text-sm text-slate-700">ใช้กำไรดำเนินงานโดยประมาณ เพราะบริษัทไม่ได้รายงานตัวเลขนี้ครบทุกปี บางปีอาจสูงหรือต่ำเกินจริงจากรายการพิเศษ เช่น คดีความ</p>}
          <Bars past={past} />
          <ul className="mt-3 space-y-1 text-sm text-slate-700">
            {past.margin_middle_pct != null && past.margin_lowest_pct != null && (
              <li>กำไรดำเนินงานต่อรายได้ ปีกลาง ๆ {percent(past.margin_middle_pct, 1)} ปีที่ต่ำสุด {percent(past.margin_lowest_pct, 1)}</li>
            )}
            {past.sector_percentile != null && <li>ทำกำไรจากสินทรัพย์ได้ดีกว่า {percent(past.sector_percentile)} ของหุ้นสหรัฐฯ ในกลุ่มเดียวกัน (เฉลี่ย 5 ปี)</li>}
            {past.high_years_without_goodwill > past.high_years && (
              <li>ถ้าไม่นับค่าความนิยมจากการซื้อกิจการ จะถึง {percent(past.high_pct)} ใน {past.high_years_without_goodwill} จาก {past.years.length} ปี (ไม่มีผลต่อระดับ)</li>
            )}
            {past.level === 'not_seen' && <li>ไม่ได้แปลว่าไม่มี บริษัทที่ลงทุนหนักหรือซื้อกิจการมากอาจยังไม่เห็นผลในตัวเลข</li>}
          </ul>
          <p className="mt-2 text-sm text-slate-700">
            ทดสอบย้อนหลัง: หุ้นที่ได้ระดับนี้ตอนสิ้นปี 2019 ทำได้ถึง {percent(past.high_pct)} ในปี 2021–2025 (ค่ากลาง) <strong>{held[0]} จาก {held[1]} บริษัท</strong>
            <span className="text-xs text-slate-600"> · นับเฉพาะบริษัทที่ยังอยู่ในตลาด</span>
          </p>
          {past.opinion && <Opinion past={past} level={past.level as keyof typeof AGREES} />}
          <p className="mt-2 text-xs text-slate-600">
            ผลตอบแทนต่อเงินทุน = กำไรดำเนินงาน ÷ (สินทรัพย์ − หนี้สินหมุนเวียน) ก่อนภาษี · อดีตไม่ได้รับประกันอนาคต และไม่ได้ใช้ในคะแนนหุ้นหรือคำแนะนำ
          </p>
        </>
      )}
    </section>
  )
}
