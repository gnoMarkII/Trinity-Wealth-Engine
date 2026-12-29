from typing import Annotated, Any, Dict, Optional

from fastapi import APIRouter, Depends, Query

from api.auth import require_session
from api.dependencies import get_ai_cost_service, get_data_health_service, get_system_health_service
from application.resilience.ai_cost_service import AiCostService
from application.resilience.data_health_service import DataHealthService
from application.resilience.health_service import SystemHealthService
from schemas.ai_cost_schemas import AiBudgetDTO, AiCostLineDTO, AiCostsDTO, SetAiBudgetDTO
from schemas.data_health_schemas import DataHealthDTO, DataProblemCountDTO

router = APIRouter(
    prefix="/api/health",
    tags=["Health"],
    dependencies=[Depends(require_session)],
)


@router.get("/components")
def get_component_health(
    service: SystemHealthService = Depends(get_system_health_service),
) -> dict[str, str]:
    """ตรวจสอบสุขภาพของ components ต่างๆ ในระบบ (API, Database, Job Worker, Market Provider, LLM)"""
    return service.get_component_health()


@router.get("/data", response_model=DataHealthDTO)
def get_data_health(service: DataHealthService = Depends(get_data_health_service)) -> DataHealthDTO:
    """สถานะของแหล่งข้อมูลทุกแหล่งที่หน้าเว็บใช้ พร้อมประวัติ 30 วัน"""
    return DataHealthDTO.model_validate(service.get_overview())


@router.get("/data/problems", response_model=DataProblemCountDTO)
def count_data_problems(service: DataHealthService = Depends(get_data_health_service)) -> DataProblemCountDTO:
    """จำนวนแหล่งข้อมูลที่มีปัญหา สำหรับตัวเลขในเมนู"""
    return DataProblemCountDTO(problem_count=service.count_problems())


@router.get("/ai-costs", response_model=AiCostsDTO)
def get_ai_costs(
    month: Annotated[Optional[str], Query(pattern=r"^20\d{2}-(0[1-9]|1[0-2])$")] = None,
    service: AiCostService = Depends(get_ai_cost_service),
) -> AiCostsDTO:
    """ค่า AI โดยประมาณของหนึ่งเดือน แยกตามงาน รุ่น และวัน (ค่าเริ่มต้นคือเดือนนี้ตามเวลาไทย)"""
    report = service.get(month)
    costs = report.costs
    return AiCostsDTO(
        month=costs.month, this_month=report.this_month, months=report.months,
        total=AiCostLineDTO.model_validate(costs.total),
        by_task=[AiCostLineDTO.model_validate(line) for line in costs.by_task],
        by_model=[AiCostLineDTO.model_validate(line) for line in costs.by_model],
        by_day=[AiCostLineDTO.model_validate(line) for line in costs.by_day],
        unreadable_lines=costs.unreadable_lines, counted_since=report.counted_since,
        budget=AiBudgetDTO.model_validate(report.budget) if report.budget else None,
        thb_per_usd=float(report.thb_per_usd) if report.thb_per_usd is not None else None,
        prices_checked_on=report.prices_checked_on.isoformat(), prices_are_old=report.prices_are_old,
    )


@router.get("/ai-costs/budget", response_model=AiBudgetDTO)
def get_ai_budget(service: AiCostService = Depends(get_ai_cost_service)) -> AiBudgetDTO:
    """ใช้งบค่า AI ของเดือนนี้ไปเท่าไร สำหรับคำเตือนในเมนู"""
    return AiBudgetDTO.model_validate(service.get_budget())


@router.put("/ai-costs/budget", response_model=AiBudgetDTO)
def set_ai_budget(body: SetAiBudgetDTO, service: AiCostService = Depends(get_ai_cost_service)) -> AiBudgetDTO:
    """ตั้งงบค่า AI ต่อเดือนเป็นดอลลาร์ หรือส่ง null เพื่อยกเลิก เป็นการเตือนเท่านั้น ไม่หยุด AI"""
    return AiBudgetDTO.model_validate(service.set_budget(body.usd))


@router.get("/harness-telemetry")
def get_harness_telemetry(
    service: SystemHealthService = Depends(get_system_health_service),
) -> Dict[str, Any]:
    """สถิติรวมของ Probe Telemetry และ Continuous Learning Loop (Pareto issues, recovery rates)"""
    return service.get_harness_telemetry()
