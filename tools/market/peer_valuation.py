"""Peer/Sector Relative Valuation — เทียบ P/E, EV/EBITDA ของหุ้นกับ basket ของหุ้นตัวแทน sector เดียวกัน

ใช้ sector (จาก yfinance .info) เลือก basket แทนการ hardcode peer ต่อ ticker — scale ได้กว้างกว่า
และบำรุงรักษาง่ายกว่า มิเรอร์ pattern เดียวกับ curated lists ใน tools/market/asset_resolver.py

ไม่รวมใน composite_score — เป็น contextual indicator แยกต่างหาก (ดู schemas/micro_quant_schemas.py)
"""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import time
from typing import Dict, List, Optional, Tuple

from langsmith import traceable

from core.logger import get_logger
from .core import _yf_info
from .quant_scoring import _linear_score
from core.portfolio.security_identity import same_security

log = get_logger(__name__)

# ครอบคลุมเฉพาะ US large-cap ที่มีสภาพคล่องสูง — TH market ยังไม่มี basket รองรับ (ได้ None/flag
# ตาม pattern เดิมที่ยอมรับว่า TH จะมีข้อมูลไม่ครบเท่า US)
_SECTOR_PEER_BASKETS: Dict[str, List[str]] = {
    "Technology": ["MSFT", "AAPL", "NVDA", "ORCL"],  # GOOGL is Communication Services on Yahoo
    "Consumer Cyclical": ["AMZN", "TSLA", "HD", "MCD"],
    "Communication Services": ["META", "GOOGL", "NFLX", "DIS"],
    "Healthcare": ["UNH", "JNJ", "PFE", "ABBV"],
    "Financial Services": ["JPM", "BAC", "WFC", "GS"],
    "Consumer Defensive": ["PG", "KO", "PEP", "WMT"],
    "Energy": ["XOM", "CVX", "COP"],
    "Industrials": ["CAT", "HON", "UNP"],
    "Utilities": ["NEE", "DUK", "SO", "D"],
    "Basic Materials": ["LIN", "SHW", "APD", "FCX"],
    "Real Estate": ["PLD", "AMT", "EQIX", "SPG"],
}

_TH_SECTOR_PEER_BASKETS: Dict[str, List[str]] = {
    "Energy": ["PTT.BK", "PTTEP.BK", "TOP.BK", "BANPU.BK"],
    "Financial Services": ["KBANK.BK", "SCB.BK", "BBL.BK", "KTB.BK"],
    "Communication Services": ["ADVANC.BK", "TRUE.BK", "INTUCH.BK"],
    "Consumer Defensive": ["CPALL.BK", "CBG.BK", "OSP.BK", "CPF.BK"],
    "Consumer Cyclical": ["CRC.BK", "HMPRO.BK", "MINT.BK", "GLOBAL.BK"],
    "Healthcare": ["BDMS.BK", "BH.BK", "BCH.BK", "CHG.BK"],
    "Industrials": ["AOT.BK", "BEM.BK", "BTS.BK"],
    "Basic Materials": ["SCC.BK", "PTTGC.BK", "IVL.BK"],
    "Technology": ["DELTA.BK", "HANA.BK", "KCE.BK", "COM7.BK"],
    "Real Estate": ["CPN.BK", "AP.BK", "LH.BK", "SPALI.BK"],
    "Utilities": ["GULF.BK", "GPSC.BK", "BGRIM.BK", "RATCH.BK"],
}

_MIN_VALID_PEERS = 2

# TTL cache แยกของไฟล์นี้ (ไม่แชร์กับ equity_quant_tool.py) — peer เดิมถูกเรียกซ้ำบ่อยข้าม ticker
# ที่วิเคราะห์ (เช่น MSFT เป็น peer ของหุ้น Technology แทบทุกตัว) จึง cache ไว้ลดโหลดจริง
_PEER_INFO_CACHE: Dict[str, Tuple[dict, float]] = {}
_PEER_INFO_ERROR_CACHE: Dict[str, float] = {}
_PEER_INFO_SUCCESS_TTL_SECONDS = 6 * 3600
_PEER_INFO_ERROR_TTL_SECONDS = 60.0


def _get_peer_info_cached(symbol: str) -> dict:
    now = time.time()
    if symbol in _PEER_INFO_CACHE:
        info, ts = _PEER_INFO_CACHE[symbol]
        if now - ts < _PEER_INFO_SUCCESS_TTL_SECONDS:
            return info
        del _PEER_INFO_CACHE[symbol]

    if symbol in _PEER_INFO_ERROR_CACHE:
        ts = _PEER_INFO_ERROR_CACHE[symbol]
        if now - ts < _PEER_INFO_ERROR_TTL_SECONDS:
            raise RuntimeError(f"cached failure for peer {symbol}")
        del _PEER_INFO_ERROR_CACHE[symbol]

    try:
        info = _yf_info(symbol)
    except Exception:
        _PEER_INFO_ERROR_CACHE[symbol] = now
        raise

    _PEER_INFO_CACHE[symbol] = (info, now)
    return info


@traceable(run_type="tool")
def fetch_peer_metrics(sector: Optional[str], exclude_ticker: str, market: str = "US") -> List[dict]:
    """ดึง trailingPE/enterpriseToEbitda ของ peer ใน sector basket เดียวกัน (ตัด self ออก)

    Returns:
        list[dict]: แต่ละ dict มี {symbol, pe, ev_ebitda} — ข้าม peer ที่ดึงข้อมูลไม่สำเร็จ (ไม่ error ทั้งชุด)
    """
    if not sector:
        return []

    basket_map = _TH_SECTOR_PEER_BASKETS if (market or "").upper() == "TH" else _SECTOR_PEER_BASKETS
    basket = basket_map.get(sector, [])
    if not basket:
        sec_lower = (sector or "").strip().lower()
        for k, v in basket_map.items():
            k_lower = k.lower()
            if k_lower == sec_lower or sec_lower in k_lower or (sec_lower in ("banking", "banks") and k == "Financial Services"):
                basket = v
                break

    peers = [p for p in basket if not same_security(p, exclude_ticker)]

    results: List[dict] = []
    for peer_symbol in peers:
        try:
            info = _get_peer_info_cached(peer_symbol)
            # Yahoo divides a value in the trading currency by EBITDA in the reporting one.
            mixed = (info.get("financialCurrency") or info.get("currency")) != info.get("currency")
            results.append({
                "symbol": peer_symbol,
                "pe": info.get("trailingPE"),
                "ev_ebitda": None if mixed else info.get("enterpriseToEbitda"),
            })
        except Exception as e:
            log.warning("fetch_peer_metrics: failed to fetch peer %s: %s", peer_symbol, e)
            continue

    return results


@traceable(run_type="parser")
def compute_peer_relative_score(
    own_pe: Optional[float],
    peer_metrics: List[dict],
) -> Tuple[Optional[float], Optional[float], Optional[int], Optional[str]]:
    """เปรียบเทียบ P/E ของหุ้นกับค่ามัธยฐาน (median) ของ peer ใน sector เดียวกัน

    ใช้ median แทน mean เพราะ peer ไม่กี่ตัวที่ P/E สูงผิดปกติ (กำไรตกชั่วคราว) ดึงค่าเฉลี่ยจนเพี้ยน
    ชื่อฟิลด์ pe_vs_peer_avg_pct คงเดิมเพื่อไม่ทำลาย API contract
    Threshold: ถูกกว่า peer median 20% ขึ้นไป → 100, แพงกว่า 50% ขึ้นไป → 0 (เชิงเส้น)

    Returns:
        (peer_relative_score, pe_vs_peer_avg_pct, peer_count, flag)
    """
    if own_pe is None or isinstance(own_pe, bool) or own_pe <= 0:
        return None, None, None, "missing_own_pe:peer_relative"

    valid_pes: List[Decimal] = []
    for p in peer_metrics:
        raw_pe = p.get("pe")
        if raw_pe is None or isinstance(raw_pe, bool):
            continue
        try:
            d = raw_pe if isinstance(raw_pe, Decimal) else Decimal(str(raw_pe))
            if d.is_finite() and d > Decimal("0"):
                valid_pes.append(d)
        except (InvalidOperation, ValueError, TypeError):
            continue

    if len(valid_pes) < _MIN_VALID_PEERS:
        return None, None, len(valid_pes), "insufficient_peers:peer_relative"

    own_pe_d = own_pe if isinstance(own_pe, Decimal) else Decimal(str(own_pe))
    ordered = sorted(valid_pes)
    mid = len(ordered) // 2
    peer_avg_pe_d = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / Decimal("2")
    pe_vs_peer_d = (((own_pe_d - peer_avg_pe_d) / peer_avg_pe_d) * Decimal("100")).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    pe_vs_peer_avg_pct = float(pe_vs_peer_d)

    score = _linear_score(pe_vs_peer_avg_pct, best=-20, worst=50)
    score = (
        float(Decimal(str(score)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
        if score is not None
        else None
    )

    return score, pe_vs_peer_avg_pct, len(valid_pes), None
