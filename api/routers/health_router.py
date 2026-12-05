from typing import Any, Dict
from fastapi import APIRouter, Depends

from api.auth import require_session
from api.dependencies import get_system_health_service
from application.resilience.health_service import SystemHealthService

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


@router.get("/harness-telemetry")
def get_harness_telemetry(
    service: SystemHealthService = Depends(get_system_health_service),
) -> Dict[str, Any]:
    """สถิติรวมของ Probe Telemetry และ Continuous Learning Loop (Pareto issues, recovery rates)"""
    return service.get_harness_telemetry()
