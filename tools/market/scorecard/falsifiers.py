"""What would prove the reasons for owning the stock wrong, each with the place its figure comes from."""
from __future__ import annotations

from typing import List, Optional

from schemas.micro_quant_schemas import EarningsGuidanceContext, ReverseDCFResult, TacticalSetup, ThesisFalsifier


def thesis_falsifiers(
    ticker: str, dcf: Optional[ReverseDCFResult], guidance: Optional[EarningsGuidanceContext], tactical: Optional[TacticalSetup],
) -> List[ThesisFalsifier]:
    falsifiers: List[ThesisFalsifier] = []

    # 1. Operating Margin Floor Falsifier
    if dcf and dcf.fixed_parameters.get("base_ebit_margin_pct"):
        base_m = float(dcf.fixed_parameters["base_ebit_margin_pct"])
        if dcf.intrinsic_value_at_peak_margin is not None:
            # The value already counts on the margin going back to the middle of the cycle
            base_m = float(dcf.normalized_mid_cycle_ebit_margin_pct)
        floor_m = round(base_m - 2.5, 1)  # 250 bps margin compression threshold
        falsifiers.append(
            ThesisFalsifier(
                falsifier_id=f"{ticker}_MARGIN_FLOOR",
                metric_name="Operating Margin (EBIT %)",
                condition=f"EBIT margin falls below {floor_m}%",
                threshold_value=floor_m,
                source_basis="forecast_driver_delta",
                source_ref="json-pointer:///fixed_parameters/base_ebit_margin_pct",
                narrative_explanation=f"หากอัตรากำไรจากการดำเนินงานลดลงต่ำกว่า {floor_m}% (ลดลงเกิน 250 bps จากฐานเดิม) แสดงว่าสูญเสีย Pricing Power หรือต้นทุนโครงสร้างเร่งตัวเกินคาด ซึ่งจะลบล้างสมมติฐาน DCF ทันที",
            )
        )

    # 2. Earnings Call Guidance Delivery Falsifier
    if guidance and guidance.status in ("available", "partial") and guidance.source_note_path:
        quotes = getattr(guidance, "key_executive_quotes", None) or getattr(guidance, "guidance_quotes", None) or []
        first_quote = quotes[0] if quotes else None
        falsifiers.append(
            ThesisFalsifier(
                falsifier_id=f"{ticker}_GUIDANCE_MISS",
                metric_name="Management Guidance Delivery",
                condition="Quarterly revenue or billings miss guidance baseline",
                threshold_value=None,
                source_basis="guidance_quote",
                source_ref=guidance.source_note_path,
                source_quote=first_quote,
                narrative_explanation="หากผลประกอบการไตรมาสถัดไปพลาดเป้า Guidance ที่ผู้บริหารให้ไว้ จะส่งผลให้นักวิเคราะห์ปรับลดประมาณการ (Negative Estimate Revisions)",
            )
        )

    # 3. Technical Structure Invalidation Falsifier
    if tactical and tactical.invalidation_stop_loss is not None:
        stop_p = tactical.invalidation_stop_loss
        # A price that is below already must not read like something that may still come
        is_broken = tactical.pullback_entry_status == "below_stop"
        falsifiers.append(
            ThesisFalsifier(
                falsifier_id=f"{ticker}_STOP_LOSS_BREAK",
                metric_name="Structural Support Breakdown",
                condition=f"Already below ${stop_p:.2f}" if is_broken else f"Weekly close below ${stop_p:.2f}",
                threshold_value=stop_p,
                source_basis="statement_baseline",
                source_ref="json-pointer:///tactical_setup/invalidation_stop_loss",
                narrative_explanation=(
                    f"ราคาหลุดแนวรับโครงสร้างสำคัญที่ ${stop_p:.2f} ไปแล้ว รูปแบบการสร้างฐานเดิมใช้ไม่ได้ จนกว่าราคาจะกลับขึ้นมายืนเหนือแนวนี้"
                ) if is_broken else f"หากราคาหลุดแนวรับโครงสร้างสำคัญที่ ${stop_p:.2f} จะถือว่ารูปแบบการสร้างฐานล้มเหลวและเข้าสู่แนวโน้มขาลง",
            )
        )
    return falsifiers
