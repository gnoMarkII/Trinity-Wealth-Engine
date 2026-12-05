[ข้อมูลเชิงปริมาณและตัวชี้วัดตลาด]
{{quant_json}}

[บทวิเคราะห์และคำบรรยายเชิงคุณภาพ]
{{narrative_json}}

Sector market evidence is supplied separately as `sector_rotation_context` in the quantitative input. Use it only as dated, deterministic relative-price evidence against SPY. Any sector fact included in an allocation rationale must cite its `snapshot_id` and metric reference, plus relevant macro observable references already present in the evidence. Sector ETF returns and rotation quadrants do not count as GDP, CPI, inflation, recession, or institutional hard-data support, and do not prove capital flows. Keep future watch thresholds hypothetical and state their exact unit and horizon. If `sector_context_status.status` is `unavailable`, continue the macro analysis using the other evidence, omit sector-based allocation claims, and preserve the supplied unavailability reason.

ส่งคืนอ็อบเจกต์ `MacroStrategyDirection` ตามกฎและโครงสร้างใน System Prompt โดยยึดหลักต่อไปนี้อย่างเคร่งครัด:
1. **หลักฐานจาก `valid_observables` เท่านั้น:** ใช้เฉพาะตัวชี้วัดใน `valid_observables` สำหรับ `observable_refs` (2–3 ID ต่อรายการ) และ `source_refs` (`invalid_observables` และ `regional_data_gaps` ใช้สำหรับอธิบายข้อจำกัดข้อมูลเท่านั้น ห้ามใช้ยกระดับความมั่นใจเป็น `medium`/`high`) คัดลอกตัวเลขจริงลง `supporting_data` เสมอ และรักษาการอ้างอิง YouTube `(Channel: VideoID)` จาก `narrative_json` หากมี
2. **โครงสร้างสินทรัพย์และตลาดไทย:** ระบุ `asset_bucket` (`equities`, `fixed_income`, `commodities`, `fx`, `cash`) และ `allocation_delta` รูปแบบ `+/-X% vs benchmark` ทุกครั้ง เมื่อมีข้อมูลตลาดไทยต้องมีอย่างน้อย 6 รายการ แยก `'US Equities'` (`region='US'`), `'SET Equities (Thailand)'` (`region='Thailand'`), `'USD vs THB'` (`region='Thailand'`), และกลุ่ม Cash (`region='Global'`) พร้อมกรอก `thailand_market_stance.rationale` เป็นภาษาไทยระดับสถาบัน สำหรับ Fed–BoT Spread ห้ามกล่าวอ้างตัวเลขเว้นแต่มี `obs_diff_us_th_policy_rate_bis` อยู่ใน `valid_observables` จริง หากไม่มีให้ระบุว่ายังประเมินส่วนต่างไม่ได้และจำกัดความมั่นใจไม่เกิน `medium`
3. **ความสอดคล้องของทองคำ เงินสด Pair Trades และ Risk Scenarios:**
   - ทองคำอ้างอิง Real Yields (`DFII10`) หรือดอลลาร์ (`DTWEXBGS`) โดยอธิบาย Real Yields สูงที่เป็นบวกว่าเป็น opportunity-cost headwind เว้นแต่มีหลักฐานว่ากำลังปรับลดลง
   - เงินสดอ้างอิง Fed Funds / 13W T-Bill / CPI / PCE ห้ามใช้ข้อความสำเร็จรูป `'Backfilled core asset class'`
   - Pair Trades และ Risk Scenarios ต้องกรอกตัวเลข/เกณฑ์ชัดเจนครบทุกฟิลด์ ห้ามคิดเลขส่วนต่างในใจเอง และต้องอ้างอิง `valid_observables` อย่างน้อย 2 รหัสสำหรับความเชื่อมั่น `medium`/`high`
4. **ความสอดคล้องของสภาวะเศรษฐกิจ (`overall_regime`) และ `divergence_note`:** เลือก `overall_regime` จาก `EconomicState` enum เท่านั้น (`Goldilocks`, `Reflation`, `Stagflation`, `Recession`, `Unknown`) — เมื่อ `Growth > 0` และ `Inflation Score < 0` ใช้ `Reflation` (คงหลักฐาน CPI/PCE ไว้ครบถ้วน ห้ามละเว้นข้อมูลจริง) ส่วน `Goldilocks` ใช้เมื่อ `Growth > 0` และ `Inflation Score >= 0` พร้อมเขียน `divergence_note` เป็นภาษาไทยสังเคราะห์ความสอดคล้อง Quant/Narrative และ Cross-Border Policy Transmission (Fed vs BoT -> USD/THB) เสมอ
5. **ภาษาผลลัพธ์:** เขียนคำบรรยายและเหตุผลทั้งหมดเป็นภาษาไทยระดับมืออาชีพทางการเงินเท่านั้น (Must output all explanations and free-text fields in Thai language) และใช้ค่า `confidence` เป็นตัวพิมพ์เล็ก (`low` / `medium` / `high`) เสมอ!
