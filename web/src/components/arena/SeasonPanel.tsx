import { useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import type {
  ArenaHallDTO, ArenaMedalDTO, ArenaOriginDTO, ArenaReviewDTO, ArenaRoundReviewDTO, ArenaSeasonDTO, ArenaSeasonReviewDTO, ArenaVerdictDTO,
} from '../../api/types'
import { monthName, shortDay, signedPct } from '../../lib/yearlyReport'
import Button from '../ui/Button'
import { CARD, lookOf, points, tone } from './arenaLabels'
import { MEDALS } from './medals'

const NUMBER = 'px-1.5 py-2 text-right tabular-nums'

/** For the tables, whose unit stands below them */
const bare = (value: number): string => signedPct(value).replace('%', '')
const HEAD = 'border-b border-edge text-left text-[11px] font-semibold text-slate-500 dark:border-white/15 dark:text-slate-400'
const QUIET = 'text-slate-500 dark:text-slate-400'
const SCREEN = { quality: 'Quality', value: 'Value' }

const monthYear = (month: string): string => `${monthName(month)} ${month.slice(0, 4)}`

function Title({ children }: { children: ReactNode }) {
  return <h3 className="mt-4 font-bold text-slate-900 dark:text-white">{children}</h3>
}

function Name({ id }: { id: string }) {
  return <strong className="font-semibold" style={{ color: lookOf(id).ink }}>{lookOf(id).short}</strong>
}

function Stock({ symbol }: { symbol: string }) {
  return <Link to={`/equity/${encodeURIComponent(symbol)}`} className="font-semibold underline underline-offset-2">{symbol}</Link>
}

function Decisions({ verdicts, dated = false }: { verdicts: ArenaVerdictDTO[]; dated?: boolean }) {
  if (verdicts.length === 0) return null
  return (
    <>
      <Title>การตัดสินใจที่ช่วยและทำร้ายที่สุด</Title>
      <ul className="mt-1 space-y-2">
        {verdicts.map((v) => (
          <li key={`${v.kind}${v.helped}`}>
            <p>
              {v.helped ? '👍' : '👎'} <Name id={v.contestant} />{' '}
              {v.kind === 'pick' && v.symbol && <>ถือ <Stock symbol={v.symbol} /></>}
              {v.kind === 'answer' && <>ปรับพอร์ตหลัง {v.about}</>}
              {v.kind === 'debate' && 'เปลี่ยนพอร์ตหลังถก'}{dated && ` รอบ ${monthName(v.month)}`}{' '}
              <strong className={`tabular-nums ${tone(v.points)}`}>{points(v.points)}</strong>
            </p>
            {v.why && <p className={QUIET}>“{v.why}”</p>}
          </li>
        ))}
      </ul>
    </>
  )
}

function Medals({ medals, season }: { medals: ArenaMedalDTO[]; season: ArenaSeasonDTO }) {
  const kinds = MEDALS.filter(({ kind }) => medals.some((m) => m.kind === kind))
  if (kinds.length === 0) return null
  return (
    <>
      <Title>เหรียญ</Title>
      <ul className="mt-1 space-y-2">
        {kinds.map(({ kind, icon, name, rule }) => (
          <li key={kind}>
            <p>
              <span aria-hidden="true">{icon}</span> <strong>{name}</strong>:{' '}
              {medals.filter((m) => m.kind === kind).map((m, i) => (
                <span key={m.contestant}>{i > 0 && ', '}<Name id={m.contestant} /> <span className="tabular-nums">{points(m.points)}</span></span>
              ))}
            </p>
            <p className={QUIET}>{rule(season)}</p>
          </li>
        ))}
      </ul>
    </>
  )
}

const OriginHeads = () => (
  <>
    <th scope="col" className={NUMBER}>เลือก sector</th>
    <th scope="col" className={NUMBER}>เลือกหุ้น</th>
    <th scope="col" className={NUMBER}>อื่นๆ</th>
  </>
)

function OriginCells({ origin }: { origin?: ArenaOriginDTO | null }) {
  return (['sectors', 'stocks', 'other'] as const).map((part) => (
    <td key={part} className={`${NUMBER} ${tone(origin?.[part] ?? 0)}`}>{origin ? bare(origin[part]) : '–'}</td>
  ))
}

const ORIGIN_NOTE = 'สามช่องขวาแยกว่าชนะหรือแพ้พอร์ตน้ำหนักเท่ากันเพราะอะไร ตัวเลขเป็นจุด “อื่นๆ” คือการปรับพอร์ตระหว่างเดือนกับค่าซื้อขาย'

function Round({ round, season }: { round: ArenaRoundReviewDTO; season: ArenaSeasonDTO }) {
  const best = round.results[0]
  return (
    <section aria-label={`สรุปรอบ ${monthYear(round.month)}`}>
      <p className="text-sm text-slate-900 dark:text-white">
        {round.champion ? <>🏆 <Name id={round.champion} /> ชนะรอบ {monthYear(round.month)}</> : `รอบ ${monthYear(round.month)} มีผู้ชนะร่วมกัน`}
        {best && <span className="tabular-nums"> {signedPct(best.gain_pct)}</span>}
      </p>
      <p className={`mt-0.5 ${QUIET}`}>
        {shortDay(round.first_day)} ถึง {shortDay(round.last_day)} · SPY {signedPct(round.index_gain_pct)} · ชนะ SPY {round.beat_index} จาก {round.results.length} ราย
      </p>
      <Decisions verdicts={round.decisions} />
      <Medals medals={round.medals} season={season} />
      {round.favourites.length > 0 && (
        <>
          <Title>หุ้นที่ AI เชียร์ที่สุด เทียบ SPY</Title>
          <p className="mt-1">
            {round.favourites.map((f, i) => (
              <span key={f.id}>{i > 0 && ' · '}<Name id={f.id} /> <Stock symbol={f.symbol} /> <span className={`tabular-nums ${tone(f.excess_pct)}`}>{points(f.excess_pct)}</span></span>
            ))}
          </p>
        </>
      )}
      <Title>ที่มาของผลรอบนี้</Title>
      <table className="mt-1 w-full">
        <caption className="sr-only">ที่มาของผลรอบ {monthYear(round.month)}</caption>
        <thead>
          <tr className={HEAD}><th scope="col" className="py-2">ผู้แข่ง</th><th scope="col" className={NUMBER}>เทียบ SPY</th><OriginHeads /></tr>
        </thead>
        <tbody>
          {round.results.map((r) => (
            <tr key={r.id} className="border-b border-edge/60 last:border-0 dark:border-white/15">
              <th scope="row" className="py-2 text-left"><Name id={r.id} /></th>
              <td className={`${NUMBER} font-semibold ${tone(r.excess_pct)}`}>{bare(r.excess_pct)}</td>
              <OriginCells origin={r.origin} />
            </tr>
          ))}
        </tbody>
      </table>
      <p className={`mt-1 ${QUIET}`}>{ORIGIN_NOTE}</p>
    </section>
  )
}

function Whole({ whole, season }: { whole: ArenaSeasonReviewDTO; season: ArenaSeasonDTO }) {
  const { screens } = whole
  return (
    <section aria-label="สรุปทั้งฤดูกาล">
      <p className="text-sm text-slate-900 dark:text-white">
        {whole.champion && <>🏆 <Name id={whole.champion} /> เป็นแชมป์ฤดูกาล</>}
        {!whole.champion && season.status === 'finished' && 'ฤดูกาลนี้มีผู้ชนะร่วมกัน'}
        {season.status === 'active' && 'ยังไม่จบฤดูกาล ตัวเลขยังเปลี่ยนได้'}
        {season.status === 'stopped' && 'หยุดกลางทาง จึงไม่มีแชมป์ฤดูกาล'}
      </p>
      <Decisions verdicts={whole.decisions} dated />
      <Title>ที่มาของผลทั้งฤดูกาล</Title>
      <table className="mt-1 w-full">
        <caption className="sr-only">ที่มาของผลทั้งฤดูกาล</caption>
        <thead>
          <tr className={HEAD}>
            <th scope="col" className="py-2">ผู้แข่ง</th>
            <th scope="col" className={NUMBER}>เทียบ SPY</th>
            <th scope="col" className={NUMBER}>แกว่งตามตลาด</th>
            <OriginHeads />
          </tr>
        </thead>
        <tbody>
          {whole.rows.map((r) => (
            <tr key={r.id} className="border-b border-edge/60 last:border-0 dark:border-white/15">
              <th scope="row" className="py-2 text-left">
                <Name id={r.id} />
                <span className="block whitespace-nowrap text-[11px] font-normal">
                  {MEDALS.filter(({ kind }) => r.medals[kind]).map(({ kind, icon, name }) => (
                    <span key={kind} title={name} className="mr-1"><span aria-hidden="true">{icon}</span><span className="sr-only">{name} </span>{r.medals[kind]}</span>
                  ))}
                </span>
              </th>
              <td className={`${NUMBER} font-semibold ${tone(r.excess_pct)}`}>{bare(r.excess_pct)}</td>
              <td className={NUMBER}>
                {r.beta == null ? '–' : r.beta.toFixed(2)}
                {r.market_pts != null && <span className={`block text-[11px] ${QUIET}`}>{bare(r.market_pts)}</span>}
              </td>
              <OriginCells origin={r.origin} />
            </tr>
          ))}
        </tbody>
      </table>
      <p className={`mt-1 ${QUIET}`}>
        {ORIGIN_NOTE} และเป็นผลบวกทีละรอบ จึงไม่เท่ากับส่วนต่างทั้งฤดูกาลพอดี “แกว่งตามตลาด” คือพอร์ตขยับกี่เท่าของ SPY บรรทัดล่างคือผลโดยประมาณจากการแกว่งมากหรือน้อยกว่าตลาด
      </p>
      <Title>อันดับจากหน้าคัดหุ้นบอกอนาคตได้ไหม</Title>
      {screens.ready ? (
        <>
          <ul className="mt-1 space-y-1">
            {screens.rows.map((s) => (
              <li key={s.screen}><strong>{SCREEN[s.screen]}</strong> ไปทางเดียวกับผลจริง {s.right} จาก {s.rounds} รอบ เฉลี่ย <span className="tabular-nums">{s.average.toFixed(2).replace('-', '−')}</span></li>
            ))}
          </ul>
          <p className={`mt-1 ${QUIET}`}>1 คืออันดับตรงกับผลทุกตัว 0 คือไม่เกี่ยวกัน ลบคือกลับทาง หกรอบยังน้อย ใช้ดูแนวโน้มเท่านั้น</p>
        </>
      ) : <p className="mt-1">ดูได้เมื่อครบ {screens.rounds_needed} รอบ น้อยกว่านั้นยังบอกอะไรไม่ได้</p>}
    </section>
  )
}

function Hall({ pages }: { pages: ArenaHallDTO[] }) {
  return (
    <section aria-label="หอเกียรติยศ">
      <h2 className="text-sm font-bold text-slate-900 dark:text-white">หอเกียรติยศ</h2>
      <ul className="mt-2 space-y-3">
        {pages.map((page) => (
          <li key={page.season_id}>
            <p>
              <strong>{monthYear(page.first_month)} ถึง {monthYear(page.last_month)}</strong>{' '}
              {page.champion ? (
                <>🏆 <Name id={page.champion} />{page.excess_pct != null && <span className="tabular-nums"> เทียบ SPY {points(page.excess_pct)}</span>}</>
              ) : { active: 'กำลังแข่ง', finished: 'ผู้ชนะร่วมกัน', stopped: 'หยุดกลางทาง ไม่มีแชมป์' }[page.status]}
            </p>
            <p className={QUIET}>{page.rounds.map((r) => `${monthName(r.month)} ${r.champion ? lookOf(r.champion).short : 'ชนะร่วมกัน'}`).join(' · ')}</p>
          </li>
        ))}
      </ul>
    </section>
  )
}

interface Props {
  season: ArenaSeasonDTO | null
  review: ArenaReviewDTO | null
  failed: boolean
  onRetry: () => void
}

/** What helped and what hurt, round by round and over the season; every number comes from the server. */
export default function SeasonPanel({ season, review, failed, onRetry }: Props) {
  const [chosen, setChosen] = useState<number | 'season' | null>(null)
  if (!review) {
    return (
      <section aria-label="สรุปผล" className={`${CARD} text-xs text-slate-700 dark:text-slate-200`}>
        {failed ? (
          <p role="alert" className="text-rose-800 dark:text-rose-300">โหลดสรุปไม่สำเร็จ <Button size="sm" variant="secondary" onClick={onRetry}>ลองใหม่</Button></p>
        ) : <p role="status">กำลังโหลดสรุป...</p>}
      </section>
    )
  }
  const { rounds, season: whole, hall } = review
  const shown = chosen ?? (season?.status === 'active' ? rounds[0]?.number : 'season')
  const round = rounds.find((r) => r.number === shown) ?? null
  return (
    <section aria-label="สรุปผล" className={`${CARD} space-y-4 text-xs text-slate-700 dark:text-slate-200`}>
      <h2 className="text-sm font-bold text-slate-900 dark:text-white">สรุปผล</h2>
      {season && (rounds.length === 0 || !whole) && <p>จบรอบแรกแล้วจะมีสรุปที่นี่ ว่าใครนำ และการตัดสินใจไหนช่วยหรือทำร้ายที่สุด</p>}
      {season && whole && rounds.length > 0 && (
        <>
          {season.too_early && (
            <p className="font-semibold text-amber-900 dark:text-amber-200">ยังเร็วไปที่จะสรุปว่าใครเก่ง ต้องครบ {season.rounds_to_rank} รอบก่อน</p>
          )}
          <div role="group" aria-label="ช่วงที่สรุป" className="flex flex-wrap gap-1">
            {[...rounds].reverse().map((r) => (
              <Button key={r.number} size="sm" variant={round?.number === r.number ? 'primary' : 'secondary'} aria-pressed={round?.number === r.number} onClick={() => setChosen(r.number)}>{monthName(r.month)}</Button>
            ))}
            <Button size="sm" variant={round ? 'secondary' : 'primary'} aria-pressed={!round} onClick={() => setChosen('season')}>ทั้งฤดูกาล</Button>
          </div>
          {round ? <Round round={round} season={season} /> : <Whole whole={whole} season={season} />}
        </>
      )}
      {hall.length > 0 && <Hall pages={hall} />}
    </section>
  )
}
