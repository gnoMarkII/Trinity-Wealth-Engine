import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import ExecutiveThesisHero from './ExecutiveThesisHero'

const show = (more: object) =>
  render(<ExecutiveThesisHero scorecard={null} baseCaseSummary="ถือหรือรอ" narrativeAnalysis="ธุรกิจเติบโตดี" {...more} />)

describe('what stands beside the text of the AI', () => {
  it('shows the facts of the system above the text and the notes below it', () => {
    show({ thingsToKnow: ['ราคาหลุดแนวรับแล้ว'], textNotes: ['บทวิเคราะห์นี้ไม่ครบทุกหัวข้อ'] })
    const facts = screen.getByRole('region', { name: 'ข้อควรรู้' })
    const notes = screen.getByRole('region', { name: 'หมายเหตุของบทวิเคราะห์' })
    expect(facts).toHaveTextContent('ราคาหลุดแนวรับแล้ว')
    expect(notes).toHaveTextContent('ไม่ครบทุกหัวข้อ')
    const text = screen.getByText('ธุรกิจเติบโตดี')
    expect(facts.compareDocumentPosition(text) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(text.compareDocumentPosition(notes) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('shows nothing for an ordinary stock or an older answer', () => {
    show({ thingsToKnow: [] })
    expect(screen.queryByRole('region', { name: 'ข้อควรรู้' })).toBeNull()
    expect(screen.queryByRole('region', { name: 'หมายเหตุของบทวิเคราะห์' })).toBeNull()
  })
})
