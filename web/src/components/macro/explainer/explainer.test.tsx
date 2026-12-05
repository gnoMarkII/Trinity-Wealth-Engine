import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { ContextTooltip } from './ContextTooltip'
import { TrafficLightSubtitle } from './TrafficLightSubtitle'
import { SafetyShieldBanner } from './SafetyShieldBanner'
import { IllustrativeAllocationPie } from './IllustrativeAllocationPie'
import { MacroGlossaryDrawer } from './MacroGlossaryDrawer'
import { SectionGuideHeader } from './SectionGuideHeader'
import {
  formatBreadthPlain,
  formatCadenceLabel,
  formatSigmaPlain,
  formatSpreadDual,
} from './macroFormatters'
import { GLOSSARY_TERMS } from './macroGlossaryTerms'

describe('Explainer UI Components', () => {
  describe('ContextTooltip', () => {
    it('renders visible trigger pill and toggles content on click', async () => {
      const user = userEvent.setup()
      render(
        <ContextTooltip
          title="Yield Curve"
          whatIsIt="กราฟเปรียบเทียบผลตอบแทนพันธบัตร"
          howToRead="ดูว่าชันหรือกลับหัว"
          impactOnMoney="บอกว่าควรระวังหุ้นหรือไม่"
        />
      )

      expect(screen.queryByRole('tooltip')).not.toBeInTheDocument()

      const button = screen.getByRole('button', { name: /คำอธิบาย: Yield Curve/ })
      expect(button).toHaveTextContent('อธิบาย')
      expect(button).toHaveAttribute('aria-expanded', 'false')
      await user.click(button)

      expect(button).toHaveAttribute('aria-expanded', 'true')
      expect(screen.getByRole('tooltip')).toBeInTheDocument()
      expect(screen.getByText('Yield Curve')).toBeInTheDocument()
      expect(screen.getByText('กราฟเปรียบเทียบผลตอบแทนพันธบัตร')).toBeInTheDocument()
      expect(screen.getByText('ดูว่าชันหรือกลับหัว')).toBeInTheDocument()
      expect(screen.getByText('บอกว่าควรระวังหุ้นหรือไม่')).toBeInTheDocument()

      const closeBtn = screen.getByText('✕')
      await user.click(closeBtn)
      expect(screen.queryByRole('tooltip')).not.toBeInTheDocument()
    })

    it('renders inside document.body portal to avoid card clipping, clamps within viewport edges, and closes on Escape', async () => {
      const user = userEvent.setup()
      const { container } = render(
        <div data-font-scale="large">
          <ContextTooltip
            title="Auction Bid-to-Cover"
            whatIsIt="อัตราส่วนยอดจองซื้อ"
            howToRead="เกิน 2.5x ดี"
            impactOnMoney="กระทบดอกเบี้ย"
          />
        </div>
      )

      const button = screen.getByRole('button', { name: /คำอธิบาย: Auction Bid-to-Cover/ })
      await user.click(button)

      const tooltip = screen.getByRole('tooltip')
      // Rendered in document.body portal (NOT trapped inside parent card's stacking context)
      expect(container.contains(tooltip)).toBe(false)
      expect(document.body.contains(tooltip)).toBe(true)
      expect(tooltip).toHaveAttribute('data-font-scale', 'large')
      expect(tooltip.style.position).toBe('fixed')
      expect(Number.parseInt(tooltip.style.left, 10)).toBeGreaterThanOrEqual(12)
      expect(Number.parseInt(tooltip.style.top, 10)).toBeGreaterThanOrEqual(12)

      // Escape key closes tooltip cleanly
      await user.keyboard('{Escape}')
      expect(screen.queryByRole('tooltip')).not.toBeInTheDocument()
    })
  })

  describe('TrafficLightSubtitle', () => {
    it('renders subtitle with correct status badge styling', () => {
      render(
        <TrafficLightSubtitle
          status="positive"
          text="เส้นชันปกติ: ตลาดยังไม่เห็นสัญญาณวิกฤต"
        />
      )
      expect(screen.getByText('เส้นชันปกติ: ตลาดยังไม่เห็นสัญญาณวิกฤต')).toBeInTheDocument()
      expect(screen.getByText('🟢')).toBeInTheDocument()
    })

    it('renders warning status', () => {
      render(
        <TrafficLightSubtitle
          status="warning"
          text="Valuation แพงเกินไป"
        />
      )
      expect(screen.getByText('Valuation แพงเกินไป')).toBeInTheDocument()
      expect(screen.getByText('⚠️')).toBeInTheDocument()
    })

    it('strips duplicate leading status emoji from text so only one icon renders', () => {
      render(
        <TrafficLightSubtitle
          status="positive"
          text="🟢 เส้นพันธบัตรไทยชันปกติ"
        />
      )
      expect(screen.getByText('เส้นพันธบัตรไทยชันปกติ')).toBeInTheDocument()
      expect(screen.getAllByText('🟢')).toHaveLength(1)
    })
  })

  describe('SectionGuideHeader', () => {
    it('renders lightweight inline what/why guide without heavy banner clutter', () => {
      render(
        <SectionGuideHeader
          title="สัญญาณพื้นฐานเศรษฐกิจสหรัฐฯ"
          whatText="เช็กเส้นดอกเบี้ยและความเครียดระบบการเงิน"
          whyText="ช่วยประเมินความเสี่ยงตลาดโลกก่อนปรับพอร์ต"
        />
      )
      expect(screen.getByText('สัญญาณพื้นฐานเศรษฐกิจสหรัฐฯ')).toBeInTheDocument()
      expect(screen.getByText(/เช็กเส้นดอกเบี้ยและความเครียดระบบการเงิน/)).toBeInTheDocument()
      expect(screen.getByText(/ช่วยประเมินความเสี่ยงตลาดโลกก่อนปรับพอร์ต/)).toBeInTheDocument()
    })
  })

  describe('SafetyShieldBanner', () => {
    it('renders TAA vs SAA shield banner', () => {
      render(<SafetyShieldBanner type="taa" />)
      expect(screen.getByText(/Tactical Asset Allocation/i)).toBeInTheDocument()
      expect(screen.getByText(/ไม่ใช่การเทขายล้างพอร์ตหลักระยะยาว/i)).toBeInTheDocument()
    })

    it('renders FX Hedge shield banner', () => {
      render(<SafetyShieldBanner type="fx_hedge" />)
      expect(screen.getByText(/FX Hedging/i)).toBeInTheDocument()
      expect(screen.getByText(/Hedge FX/i)).toBeInTheDocument()
    })

    it('renders Invalidation Trigger banner', () => {
      render(<SafetyShieldBanner type="invalidation" />)
      expect(screen.getByText(/Invalidation Triggers/i)).toBeInTheDocument()
      expect(screen.getByText(/เบรกเกอร์ตัดไฟ/i)).toBeInTheDocument()
    })
  })

  describe('IllustrativeAllocationPie', () => {
    it('calculates total 100 THB with 5 distinct category colors and action bridge CTA', async () => {
      const user = userEvent.setup()
      const onCompare = vi.fn()
      const { container } = render(
        <IllustrativeAllocationPie
          overallRegime="Reflation"
          onComparePortfolio={onCompare}
          allocations={[
            { asset_class: 'US Equities', stance: 'underweight', allocation_delta: '-5%' },
            { asset_class: 'SET Equities', stance: 'overweight', allocation_delta: '+3%' },
            { asset_class: 'US Treasuries', stance: 'overweight', allocation_delta: '+2%' },
            { asset_class: 'Gold', stance: 'neutral', allocation_delta: '0%' },
          ]}
        />
      )

      expect(screen.getByText(/ตัวอย่างแบ่งเงินก้อนใหม่ 100 บาท/i)).toBeInTheDocument()
      expect(screen.getByText(/อิงสภาวะ Reflation/i)).toBeInTheDocument()
      expect(screen.getByText(/หุ้นสหรัฐฯ/i)).toBeInTheDocument()
      expect(screen.getByText(/หุ้นไทย/i)).toBeInTheDocument()
      expect(screen.getByText(/พันธบัตรรัฐบาล/i)).toBeInTheDocument()
      expect(screen.getByText(/ทองคำ/i)).toBeInTheDocument()
      expect(screen.getByText(/เงินสด \/ ตลาดเงิน/i)).toBeInTheDocument()

      // Verify 5 distinct dot colors (no duplicate blue between US Equities & Bonds)
      expect(container.querySelector('.bg-sky-500')).toBeInTheDocument()
      expect(container.querySelector('.bg-emerald-500')).toBeInTheDocument()
      expect(container.querySelector('.bg-indigo-500')).toBeInTheDocument()
      expect(container.querySelector('.bg-amber-500')).toBeInTheDocument()
      expect(container.querySelector('.bg-teal-500')).toBeInTheDocument()

      const compareBtn = screen.getByRole('button', { name: /เทียบสัดส่วนนี้กับพอร์ตของฉัน/i })
      await user.click(compareBtn)
      expect(onCompare).toHaveBeenCalledTimes(1)
    })

    it('adjusts base weights dynamically by macro regime (Goldilocks vs Recession)', () => {
      const { rerender } = render(<IllustrativeAllocationPie overallRegime="Goldilocks" allocations={[]} />)
      expect(screen.getByTitle(/หุ้นสหรัฐฯ.*36 บาท/)).toBeInTheDocument()

      rerender(<IllustrativeAllocationPie overallRegime="Recession" allocations={[]} />)
      expect(screen.getByTitle(/หุ้นสหรัฐฯ.*12 บาท/)).toBeInTheDocument()
      expect(screen.getByTitle(/พันธบัตรรัฐบาล.*32 บาท/)).toBeInTheDocument()
      expect(screen.getByTitle(/เงินสด \/ ตลาดเงิน.*30 บาท/)).toBeInTheDocument()
    })
  })

  describe('macroFormatters', () => {
    it('formats spreads in dual % + bps while preserving fractional bps', () => {
      expect(formatSpreadDual(275)).toBe('+2.75% (+275 bps)')
      expect(formatSpreadDual(262.5)).toBe('+2.625% (+262.5 bps)')
      expect(formatSpreadDual(-50)).toBe('−0.50% (−50 bps)')
      expect(formatSpreadDual(null)).toBe('—')
    })

    it('translates sigma, breadth, and cadence to plain Thai', () => {
      expect(formatSigmaPlain(-1.5)).toEqual({
        valueText: '-1.50 σ',
        plainLabel: 'ผ่อนคลายกว่าค่าเฉลี่ย',
        isElevated: false,
      })
      expect(formatSigmaPlain(0.75).isElevated).toBe(true)
      expect(formatBreadthPlain(300, 150).ratioText).toBe('2.00x')
      expect(formatBreadthPlain(300, 150).status).toBe('positive')
      expect(formatCadenceLabel('Quarterly')).toBe('รายไตรมาส')
      expect(formatCadenceLabel('Monthly')).toBe('รายเดือน')
    })
  })

  describe('MacroGlossaryDrawer', () => {
    it('returns null when isOpen is false', () => {
      const { container } = render(
        <MacroGlossaryDrawer isOpen={false} onClose={() => {}} />
      )
      expect(container).toBeEmptyDOMElement()
    })

    it('renders all 25 terms and filters by search text', async () => {
      const user = userEvent.setup()
      const onClose = vi.fn()
      render(<MacroGlossaryDrawer isOpen={true} onClose={onClose} />)

      expect(screen.getByText('คู่มือคำศัพท์ Macro ภาษาคน')).toBeInTheDocument()
      expect(screen.getByText(`แสดง ${GLOSSARY_TERMS.length} จาก ${GLOSSARY_TERMS.length} คำศัพท์`)).toBeInTheDocument()

      const searchInput = screen.getByPlaceholderText(/ค้นหาคำศัพท์/i)
      await user.type(searchInput, 'ERP')

      expect(screen.getByText('Equity Risk Premium (ERP)')).toBeInTheDocument()
      expect(screen.queryByText('Goldilocks Economy')).not.toBeInTheDocument()

      const closeButtons = screen.getAllByRole('button', { name: /ปิด/i })
      expect(closeButtons.length).toBeGreaterThan(0)
      await user.click(closeButtons[0]!)
      expect(onClose).toHaveBeenCalled()
    })
  })
})
