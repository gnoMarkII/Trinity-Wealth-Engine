import type { ArenaCiteDTO } from '../../api/types'
import { citeText } from './citeLabels'

/** The numbers a reason rests on. The server has checked them against the data the AI was given. */
export default function Cites({ cites }: { cites: ArenaCiteDTO[] }) {
  if (cites.length === 0) return null
  return <span className="block text-[11px] font-normal tabular-nums text-slate-500 dark:text-slate-400">{cites.map(citeText).join(' · ')}</span>
}
