import { useMemo } from 'react'
import type { ScreenerStockDTO } from '../../api/types'
import { BubbleChart, type BubbleItem } from '../charts/BubbleChart'
import { SECTORS, formatMarketCap } from './screenerLabels'

interface Props {
  stocks: ScreenerStockDTO[]
  selected: string | null
  onSelect: (symbol: string) => void
}

const ON_LIST = '#0d9488'
const OFF_LIST = '#64748b'
const SCORE_LIMITS: [number, number] = [0, 100]

/** The stocks of the list by cheapness and quality, both compared within their own sector. */
export default function ScreenerMap({ stocks, selected, onSelect }: Props) {
  const items = useMemo(
    () =>
      stocks.flatMap<BubbleItem>((s) =>
        s.cheapness_score == null || s.quality_score == null || !s.market_cap
          ? []
          : [
              {
                id: s.symbol,
                label: s.symbol,
                group: `${s.name} · ${SECTORS[s.sector] ?? s.sector}`,
                x: s.cheapness_score,
                y: s.quality_score,
                size: s.market_cap,
                color: s.is_member ? ON_LIST : OFF_LIST,
              },
            ],
      ),
    [stocks],
  )
  const missing = stocks.length - items.length

  return (
    <div className="space-y-2">
      <BubbleChart
        data={items}
        title="ถูกแค่ไหน เทียบกับคุณภาพ"
        subtitle="ยิ่งอยู่ขวาบน ยิ่งถูกและคุณภาพดีเมื่อเทียบใน sector เดียวกัน กดวงเพื่อดูรายละเอียด"
        xLabel="ความถูก"
        yLabel="คุณภาพ"
        sizeLabel="มูลค่าบริษัท"
        height={460}
        limits={SCORE_LIMITS}
        formatSize={formatMarketCap}
        selectedId={selected}
        onBubbleClick={(item) => onSelect(item.id)}
      />
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 px-1 text-xs text-slate-600">
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: ON_LIST }} aria-hidden="true" /> ผ่านเกณฑ์
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: OFF_LIST }} aria-hidden="true" /> ยังไม่ผ่านเกณฑ์
        </span>
        {missing > 0 && <span>ไม่แสดง {missing} ตัว เพราะข้อมูลไม่พอคิดคะแนนทั้งสองด้าน</span>}
      </div>
    </div>
  )
}
