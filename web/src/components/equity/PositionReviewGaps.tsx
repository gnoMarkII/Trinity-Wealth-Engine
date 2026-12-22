import React from 'react'

/** Lists the figures a position review could not obtain, and the limits of those it shows. */
export const PositionReviewGaps: React.FC<{ gaps?: string[] }> = ({ gaps }) => {
  if (!gaps || gaps.length === 0) return null

  return (
    <div data-testid="position-review-gaps" className="p-4 rounded-xl bg-surface border border-edge/70 space-y-2">
      <h4 className="text-sm font-bold text-slate-900">ข้อมูลที่ขาดและข้อจำกัดของตัวเลข</h4>
      <ul className="list-disc pl-5 space-y-1 text-xs text-slate-600 leading-relaxed">
        {gaps.map((gap) => (
          <li key={gap}>{gap}</li>
        ))}
      </ul>
    </div>
  )
}
