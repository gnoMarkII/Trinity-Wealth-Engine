import { render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import ResetConfirmModal from './ResetConfirmModal'

vi.mock('../../../api/client', () => ({ api: { resetPortfolioCleanSlate: vi.fn() } }))

it('says that the trades, dividends and cash movements go too', () => {
  render(<ResetConfirmModal selectedPortfolioId="default" onClose={vi.fn()} onSuccess={vi.fn()} />)

  expect(screen.getByText(/ลบประวัติซื้อขาย เงินปันผล และรายการฝาก\/ถอนทั้งหมด/)).toBeInTheDocument()
  expect(screen.getByText(/ผลงานรายปีและกำไรที่ขายแล้วจึงหายไปด้วย/)).toBeInTheDocument()
  expect(screen.getByText(/ไฟล์สำรอง.*ไม่มีปุ่มกู้คืน/)).toBeInTheDocument()
})
