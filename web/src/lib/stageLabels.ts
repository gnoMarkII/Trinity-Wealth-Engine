/** Shared human-readable labels for Weinstein price stages and tactical setup reasons. */

export function formatPriceStageLabel(stage?: string | null): string {
  if (!stage) return 'N/A'
  const upper = stage.toUpperCase()
  if (upper.includes('STAGE_1') || upper.includes('ACCUMULATION')) {
    return 'Stage 1 สะสมพลัง'
  }
  if (upper.includes('STAGE_2') || upper.includes('MARKUP')) {
    return 'Stage 2 ขาขึ้น'
  }
  if (upper.includes('STAGE_3') || upper.includes('DISTRIBUTION')) {
    return 'Stage 3 แจกจ่าย'
  }
  if (upper.includes('STAGE_4') || upper.includes('MARKDOWN')) {
    return 'Stage 4 ขาลง'
  }
  return stage.replace(/_/g, ' ')
}

const SETUP_REASON_LABELS: Record<string, string> = {
  pre_trigger_structure_intact: 'โครงสร้างยังไม่เสีย — รอสัญญาณ',
  in_buy_zone: 'อยู่ในโซนเข้าซื้อ',
  extended_above_zone: 'ราคาสูงกว่าโซนซื้อ',
  above_buy_zone: 'ราคาสูงกว่าโซนซื้อ',
  below_buy_zone: 'หลุดต่ำกว่าโซนซื้อ',
  at_or_above_target: 'ราคาแตะหรือเหนือเป้าเทรด',
  stage_4_markdown: 'Stage 4 ขาลง — รอสร้างฐาน',
  stage_3_distribution: 'Stage 3 แจกจ่าย — ระวังแรงขาย',
  stage_1_accumulation: 'Stage 1 สะสมพลัง — รอเบรกเอาท์',
  insufficient_history: 'ประวัติราคาไม่เพียงพอ',
}

export function formatSetupReasonLabel(reason?: string | null): string {
  if (!reason) return 'ตัวกรองจังหวะเวลา'
  const key = reason.trim().toLowerCase()
  if (SETUP_REASON_LABELS[key]) {
    return SETUP_REASON_LABELS[key]
  }
  return reason.replace(/_/g, ' ')
}
