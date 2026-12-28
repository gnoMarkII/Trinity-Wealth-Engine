"""HTTP route of the net worth page."""
from fastapi import APIRouter, Depends

from api.auth import require_session
from api.dependencies import get_net_worth_service
from api.error_mapping import handle_domain_exceptions
from api.schemas.net_worth import NetWorthDTO
from application.net_worth.service import NetWorthService

router = APIRouter(prefix="/api/net-worth", tags=["net-worth"], dependencies=[Depends(require_session)])


@router.get("", response_model=NetWorthDTO)
def get_net_worth(service: NetWorthService = Depends(get_net_worth_service)) -> NetWorthDTO:
    """ยอดรวมของทุกพอร์ตจากยอดที่บันทึกไว้ ไม่ดึงราคาใหม่"""
    with handle_domain_exceptions():
        return NetWorthDTO.model_validate(service.get())
