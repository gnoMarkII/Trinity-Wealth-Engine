"""Dates on which governments and central banks announce the figures markets watch."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Literal, Optional
from zoneinfo import ZoneInfo

BANGKOK = ZoneInfo("Asia/Bangkok")
_NEW_YORK = "America/New_York"


@dataclass(frozen=True)
class ReleaseKind:
    title: str
    why: str
    country: Literal["US", "TH", "EU", "JP"]
    importance: Literal["high", "medium"]
    source_name: str
    source_url: str
    timezone: str


_BLS_URL = "https://www.bls.gov/schedule/"
_BEA_URL = "https://www.bea.gov/news/schedule"

RELEASE_KINDS: dict[str, ReleaseKind] = {
    "fed_rate": ReleaseKind(
        "ผลประชุมดอกเบี้ย Fed",
        "กำหนดดอกเบี้ยของสหรัฐ มีผลต่อราคาหุ้น พันธบัตร ทอง และค่าเงินบาท",
        "US", "high", "Federal Reserve", "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", _NEW_YORK,
    ),
    "bot_rate": ReleaseKind(
        "ผลประชุมดอกเบี้ย กนง.",
        "กำหนดดอกเบี้ยของไทย มีผลต่อเงินฝาก เงินกู้ ตราสารหนี้ไทย และค่าเงินบาท",
        "TH", "high", "ธนาคารแห่งประเทศไทย", "https://www.bot.or.th/en/our-roles/monetary-policy/mpc-meeting.html", "Asia/Bangkok",
    ),
    "ecb_rate": ReleaseKind(
        "ผลประชุมดอกเบี้ยยุโรป (ECB)",
        "กำหนดดอกเบี้ยของกลุ่มยูโร มีผลต่อหุ้นยุโรปและค่าเงินยูโร",
        "EU", "medium", "European Central Bank", "https://www.ecb.europa.eu/press/calendars/mgcgc/html/index.en.html", "Europe/Berlin",
    ),
    "boj_rate": ReleaseKind(
        "ผลประชุมดอกเบี้ยญี่ปุ่น (BOJ)",
        "กำหนดดอกเบี้ยของญี่ปุ่น มีผลต่อค่าเงินเยนและเงินทุนที่กู้เยนไปลงทุนทั่วโลก",
        "JP", "medium", "Bank of Japan", "https://www.boj.or.jp/en/mopo/mpmsche_minu/index.htm", "Asia/Tokyo",
    ),
    "us_cpi": ReleaseKind(
        "เงินเฟ้อสหรัฐ (CPI)",
        "บอกว่าราคาสินค้าขึ้นเร็วแค่ไหน เป็นตัวเลขหลักที่ตลาดใช้คาดดอกเบี้ย Fed",
        "US", "high", "Bureau of Labor Statistics", _BLS_URL, _NEW_YORK,
    ),
    "us_jobs": ReleaseKind(
        "การจ้างงานสหรัฐ",
        "บอกจำนวนงานใหม่และอัตราว่างงาน ใช้ดูว่าเศรษฐกิจร้อนแรงหรือชะลอ",
        "US", "high", "Bureau of Labor Statistics", _BLS_URL, _NEW_YORK,
    ),
    "us_pce": ReleaseKind(
        "เงินเฟ้อ PCE และรายได้สหรัฐ",
        "เป็นตัววัดเงินเฟ้อที่ Fed ใช้ตั้งเป้าหมาย 2%",
        "US", "high", "Bureau of Economic Analysis", _BEA_URL, _NEW_YORK,
    ),
    "us_gdp": ReleaseKind(
        "GDP สหรัฐ",
        "บอกว่าเศรษฐกิจสหรัฐโตเร็วแค่ไหน แต่ละไตรมาสประกาศหลายรอบ รอบแรกมักมีผลมากที่สุด",
        "US", "high", "Bureau of Economic Analysis", _BEA_URL, _NEW_YORK,
    ),
    "us_ppi": ReleaseKind(
        "ราคาผู้ผลิตสหรัฐ (PPI)",
        "บอกต้นทุนของผู้ผลิต ซึ่งอาจส่งต่อเป็นเงินเฟ้อในภายหลัง",
        "US", "medium", "Bureau of Labor Statistics", _BLS_URL, _NEW_YORK,
    ),
    "us_retail": ReleaseKind(
        "ยอดค้าปลีกสหรัฐ",
        "บอกว่าคนอเมริกันใช้จ่ายมากแค่ไหน ซึ่งเป็นส่วนใหญ่ของเศรษฐกิจ",
        "US", "medium", "US Census Bureau", "https://www.census.gov/economic-indicators/", _NEW_YORK,
    ),
}


@dataclass(frozen=True)
class EconomicRelease:
    """One announcement, dated where it is made; ``at`` is None when no official time is known."""

    kind: str
    day: date
    at: Optional[time] = None

    def __post_init__(self) -> None:
        if self.kind not in RELEASE_KINDS:
            raise ValueError(f"unknown release kind: {self.kind}")

    def in_bangkok(self) -> tuple[date, Optional[time]]:
        """The Thai date and time; a Fed decision, for example, comes the next morning."""
        if self.at is None:
            return self.day, None
        local = datetime.combine(self.day, self.at, ZoneInfo(RELEASE_KINDS[self.kind].timezone))
        thai = local.astimezone(BANGKOK)
        return thai.date(), thai.time()
