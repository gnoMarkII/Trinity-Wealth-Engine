from typing import Any, Dict
from fastapi import APIRouter, Depends

from api.auth import require_session
from api.dependencies import get_data_health_service, get_system_health_service
from application.resilience.data_health_service import DataHealthService
from application.resilience.health_service import SystemHealthService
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


@router.get("/harness-telemetry")
def get_harness_telemetry(
    service: SystemHealthService = Depends(get_system_health_service),
) -> Dict[str, Any]:
    """สถิติรวมของ Probe Telemetry และ Continuous Learning Loop (Pareto issues, recovery rates)"""
    return service.get_harness_telemetry()
