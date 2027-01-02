"""Every outside source the web app reads: where it is used and what is lost without it.

Code that reads a new source adds it here; tests/architecture/test_data_sources_registered.py fails otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Dict, Optional, Tuple

PAGES: Dict[str, str] = {
    "portfolio": "All-Asset Portfolio",
    "advisory": "Advisory Desk",
    "macro": "Macroeconomic",
    "screener": "Stock Screener",
    "arena": "Stock Arena",
    "equity": "Equity Analysis",
    "funds": "Fund Analysis",
    "digest": "Daily Digest",
    "manager": "Trinity AI Advisor",
    "roundtable": "Guru Roundtable",
}


@dataclass(frozen=True)
class Dataset:
    name: str
    provider: str
    pages: Tuple[str, ...]  # empty when only the API offers it
    impact: str  # what the pages lose while this source is down
    called: str = field(kw_only=True)  # what makes the app read it, following the word "เมื่อ"
    max_age: timedelta = timedelta(days=2)  # older than this, a good answer says nothing about today
    owned: bool = False  # the items come from the user's own lists, so one missing item matters
    may_be_empty: bool = False  # an empty answer proves nothing: no dividends, or a silent failure
    checked: bool = True  # False when nothing in the server reads it, so its state cannot be known


_WEEK = timedelta(days=7)
_MONTH = timedelta(days=31)

DATASETS: Dict[str, Dataset] = {
    # Portfolio
    "portfolio.prices": Dataset("ราคาหุ้นและทองในพอร์ต", "Yahoo Finance", ("portfolio", "advisory"),
                                "มูลค่าพอร์ตคิดจากราคาเดิมของตัวที่ขาด", owned=True,
                                called="กดอัปเดตราคา หรือถึงรอบที่ระบบบันทึกพอร์ตประจำวัน"),
    "portfolio.fund_nav": Dataset("NAV กองทุนในพอร์ต", "Finnomena", ("portfolio", "advisory", "funds"),
                                  "มูลค่ากองทุนคิดจาก NAV เดิม", owned=True,
                                  called="กดอัปเดตราคา หรือถึงรอบที่ระบบบันทึกพอร์ตประจำวัน"),
    "portfolio.fx": Dataset("อัตราแลกเปลี่ยน USD/THB", "Yahoo Finance", ("portfolio", "advisory"),
                            "สินทรัพย์ดอลลาร์ทั้งหมดแปลงเป็นบาทด้วยอัตราเดิม", owned=True,
                            called="กดอัปเดตราคา หรือถึงรอบที่ระบบบันทึกพอร์ตประจำวัน"),
    "portfolio.fundamentals": Dataset("P/E และเงินปันผลของหุ้นในพอร์ต", "Yahoo Finance", ("portfolio",),
                                      "ค่าพื้นฐานในตารางหุ้นเป็นของเดิม", _WEEK, owned=True,
                                      called="กดอัปเดตราคาในหน้า Portfolio"),
    "portfolio.price_history": Dataset("ราคาย้อนหลังของสินทรัพย์ในพอร์ต", "Yahoo Finance และ Finnomena", ("portfolio",),
                                       "แท็บผลงานหยุดอยู่ที่ผลครั้งล่าสุด", owned=True,
                                       called="ถึงเวลา 06:00 ของแต่ละวัน รายการซื้อขายเปลี่ยน หรือกดอัปเดตในแท็บผลงาน"),
    "portfolio.dividends": Dataset("ประวัติเงินปันผลรายหุ้น", "Yahoo Finance", ("portfolio", "equity"),
                                   "เงินปันผลที่ควรได้รับหรือจุดปันผลบนกราฟอาจไม่ครบ", _WEEK, may_be_empty=True,
                                   called="ทุกเช้า กดอัปเดตราคา หรือเปิดปฏิทินหรือกราฟของหุ้นที่ถือ"),
    "portfolio.mail": Dataset("อีเมลใบยืนยันการซื้อขาย", "Gmail", ("portfolio",),
                              "ดึงรายการซื้อขายจากอีเมลไม่ได้", _MONTH, may_be_empty=True,
                              called="กดดึงรายการซื้อขายจาก Gmail"),
    "portfolio.statements": Dataset("Statement กองทุนสำรองเลี้ยงชีพ", "ไฟล์ที่นำเข้าเอง", ("portfolio",),
                                    "มูลค่า PVD เป็นของ Statement ล่าสุดที่นำเข้า", checked=False,
                                    called="นำเข้าไฟล์ Statement"),
    # Calendars
    "calendar.company": Dataset("วันประกาศงบและวัน XD", "Yahoo Finance", ("macro", "equity"),
                                "วันสำคัญของหุ้นที่ถือหรือติดตามอาจหายไปจากปฏิทิน", owned=True,
                                called="เปิดปฏิทิน"),
    "calendar.economic": Dataset("วันประกาศตัวเลขเศรษฐกิจ", "ธนาคารกลางและหน่วยงานรัฐ", ("macro",),
                                 "ปฏิทินใช้กำหนดการเดิมหรือขาดบางหน่วยงาน", owned=True,
                                 called="เปิดปฏิทิน"),
    # Stock screener
    "screener.market": Dataset("ตัวเลขหุ้นทั้งตลาดสหรัฐ", "Yahoo Finance", ("screener",),
                               "อันดับหุ้นเป็นของรอบก่อน", _WEEK,
                               called="หน้า Stock Screener อัปเดตผลคัดหุ้น ซึ่งทำอย่างมากวันละครั้ง"),
    "screener.dividend_growth": Dataset("ประวัติการจ่ายปันผลของหุ้นทั้งตลาด", "Yahoo Finance", ("screener",),
                                        "สูตรปันผลใช้ประวัติของรอบก่อน หรือพักไว้", _WEEK,
                                        called="หน้า Stock Screener อัปเดตผลคัดหุ้น ซึ่งทำอย่างมากวันละครั้ง"),
    "screener.sec_accounts": Dataset("งบปีของบริษัทสหรัฐทั้งตลาด", "SEC EDGAR", ("screener",),
                                     "อันดับหุ้นเป็นของรอบก่อน", _WEEK,
                                     called="หน้า Stock Screener อัปเดตผลคัดหุ้น ซึ่งทำอย่างมากวันละครั้ง"),
    "screener.other_accounts": Dataset("งบปีของบริษัทที่งบ SEC ไม่มีหรือไม่ครบ", "Yahoo Finance", ("screener",),
                                       "บริษัทต่างชาติและบางบริษัทสหรัฐไม่มีคะแนนจากงบ", _MONTH,
                                       called="หน้า Stock Screener อัปเดตผลคัดหุ้น ซึ่งทำอย่างมากวันละครั้ง"),
    "screener.rates": Dataset("อัตราแลกเปลี่ยนของบริษัทต่างชาติ", "Yahoo Finance", ("screener",),
                              "เทียบงบของบริษัทต่างชาติเป็นดอลลาร์ไม่ได้", _WEEK,
                              called="หน้า Stock Screener อัปเดตผลคัดหุ้น ซึ่งทำอย่างมากวันละครั้ง"),
    "screener.mentions": Dataset("จำนวนครั้งที่หุ้นถูกพูดถึงบน Reddit", "ApeWisdom", ("screener",),
                                 "แท็บคนพูดถึงแสดงรายชื่อของรอบก่อน หรือไม่มีรายชื่อ", _WEEK,
                                 called="เปิดแท็บคนพูดถึงในหน้า Stock Screener"),
    "screener.buzz_quotes": Dataset("ชื่อและราคาของหุ้นที่ถูกพูดถึง", "Yahoo Finance", ("screener",),
                                    "แท็บคนพูดถึงแสดงรายชื่อของรอบก่อน หรือไม่มีรายชื่อ", _WEEK,
                                    called="เปิดแท็บคนพูดถึงในหน้า Stock Screener"),
    "screener.trending": Dataset("หุ้นที่คนค้นหามากบน Yahoo", "Yahoo Finance", ("screener",),
                                 "แท็บคนพูดถึงไม่มีป้ายติดกระแส Yahoo", _WEEK,
                                 called="เปิดแท็บคนพูดถึงในหน้า Stock Screener"),
    "arena.prices": Dataset("ราคาหุ้นของสนามแข่งพอร์ตจำลอง", "Yahoo Finance", ("arena",),
                            "ผลของสนามหยุดอยู่ที่วันล่าสุดที่ปิดบัญชีได้", timedelta(days=5),
                            called="งานเบื้องหลังของสนามปิดบัญชีวันที่ตลาดปิดแล้ว"),
    # Economy and markets
    "macro.fred_csv": Dataset("ตัวเลขเศรษฐกิจสหรัฐสำหรับผู้ช่วย AI", "FRED", ("macro",), "ผู้ช่วย AI ตอบด้วยตัวเลขเก่าหรือตอบไม่ได้", _WEEK,
                              called="สั่ง AI วิจัยเศรษฐกิจ"),
    "macro.fred": Dataset("ตัวเลขเศรษฐกิจในรายงาน Macro", "FRED", ("macro", "equity"),
                          "รายงานเศรษฐกิจและการประเมินมูลค่าขาดตัวเลขจริง", _MONTH,
                          called="สั่งทำรายงาน Macro"),
    "macro.markets": Dataset("ราคาดัชนีและสินทรัพย์ในรายงาน Macro", "Yahoo Finance", ("macro",),
                             "รายงานเศรษฐกิจขาดราคาตลาดบางตัว", _MONTH,
                             called="สั่งทำรายงาน Macro"),
    "macro.risk_premium": Dataset("ส่วนชดเชยความเสี่ยงของตลาดหุ้น", "Damodaran (NYU)", ("macro", "equity"),
                                  "การประเมินมูลค่าใช้ค่าคงที่แทน", _MONTH,
                                  called="สั่งทำรายงาน Macro"),
    "macro.policy_rates": Dataset("ดอกเบี้ยนโยบายทั่วโลก", "BIS", ("macro",), "ตารางดอกเบี้ยนโยบายขาดหรือเก่า", _WEEK,
                                  called="เปิดหน้า Macro"),
    "macro.treasury": Dataset("พันธบัตรและหนี้รัฐบาลสหรัฐ", "US Treasury", ("macro",), "เส้นอัตราผลตอบแทนและผลประมูลขาดหรือเก่า", _WEEK,
                              called="เปิดหน้า Macro"),
    "macro.money_market": Dataset("ดอกเบี้ยตลาดเงินสหรัฐ", "New York Fed", ("macro",), "ดอกเบี้ย SOFR และ EFFR ขาดหรือเก่า", _WEEK,
                                  called="สั่ง AI วิจัยเศรษฐกิจ หรือส่งข้อมูล Macro เข้า NotebookLM"),
    "macro.stress": Dataset("ดัชนีความตึงเครียดทางการเงิน", "OFR", ("macro",), "ตัววัดความเสี่ยงของระบบขาดหรือเก่า", _WEEK,
                            called="เปิดแท็บสหรัฐในหน้า Macro"),
    "macro.volatility": Dataset("ความผันผวนของสินค้าโภคภัณฑ์", "Cboe", ("macro",), "ค่าความผันผวนขาดหรือเก่า", _WEEK,
                                called="เปิดแท็บสหรัฐในหน้า Macro"),
    "macro.positioning": Dataset("สถานะซื้อขายในตลาดล่วงหน้า", "CFTC", ("macro",), "สถานะของกองทุนใหญ่ขาดหรือเก่า", _MONTH,
                                 called="เปิดแท็บสหรัฐในหน้า Macro"),
    "macro.crypto": Dataset("ราคาอ้างอิง Bitcoin", "ตลาดคริปโตและ Yahoo Finance", ("macro",), "ราคาอ้างอิงคริปโตขาดหรือเก่า", _WEEK,
                            called="เปิดแท็บสหรัฐในหน้า Macro"),
    "macro.crypto_perps": Dataset("สัญญาล่วงหน้าคริปโต", "Hyperliquid", (), "ข้อมูลสัญญาคริปโตขาดหรือเก่า", _WEEK,
                                  called="มีโปรแกรมเรียก API นี้โดยตรง"),
    "macro.stablecoins": Dataset("ปริมาณ Stablecoin", "DefiLlama", ("macro",), "สภาพคล่องฝั่งคริปโตขาดหรือเก่า", _WEEK,
                                 called="เปิดแท็บสหรัฐในหน้า Macro"),
    "macro.etf_flows_farside": Dataset("เงินเข้าออก ETF คริปโต", "Farside", ("macro",), "กระแสเงิน ETF ขาดหรือเก่า", _WEEK,
                                       called="เปิดแท็บสหรัฐในหน้า Macro"),
    "macro.etf_flows_soso": Dataset("เงินเข้าออก ETF คริปโต (แหล่งที่สอง)", "SoSoValue", ("macro",), "กระแสเงิน ETF ใช้ค่าที่เก็บไว้", _WEEK,
                                    called="เปิดแท็บสหรัฐในหน้า Macro"),
    "macro.predictions": Dataset("ตลาดคาดการณ์เหตุการณ์", "Polymarket", ("macro",), "ความน่าจะเป็นจากตลาดคาดการณ์ขาดหรือเก่า", _WEEK,
                                 called="สั่ง AI วิจัยเศรษฐกิจ หรือส่งข้อมูล Macro เข้า NotebookLM"),
    "macro.thai_gold": Dataset("ราคาทองคำไทย", "สมาคมค้าทองคำ", ("macro",), "ราคาทองไทยขาดหรือเก่า", _WEEK,
                               called="เปิดแท็บไทยในหน้า Macro"),
    "macro.thai_market": Dataset("กระแสเงินและภาพรวมตลาดหุ้นไทย", "Settrade", ("macro",), "ข้อมูลตลาดหุ้นไทยขาดหรือเก่า", _WEEK,
                                 called="เปิดแท็บไทยในหน้า Macro"),
    "macro.thai_bonds": Dataset("เส้นอัตราผลตอบแทนพันธบัตรไทย", "ThaiBMA", ("macro", "equity"), "ดอกเบี้ยพันธบัตรไทยขาดหรือเก่า", _WEEK,
                                called="เปิดแท็บไทยในหน้า Macro"),
    "macro.thai_debt": Dataset("หนี้สาธารณะไทย", "สบน. กระทรวงการคลัง", ("macro",), "หนี้สาธารณะขาดหรือเก่า", _MONTH,
                               called="เปิดแท็บไทยในหน้า Macro"),
    "macro.thai_sec": Dataset("สถิติกองทุนและตราสารหนี้ไทย", "ก.ล.ต. ไทย", ("macro",), "สถิติของ ก.ล.ต. ขาดหรือเก่า", _MONTH,
                              called="สั่ง AI วิจัยเศรษฐกิจ หรือส่งข้อมูล Macro เข้า NotebookLM"),
    "macro.thai_cpi": Dataset("เงินเฟ้อไทย", "สนค. กระทรวงพาณิชย์", ("macro",), "เงินเฟ้อไทยใช้แหล่งสำรองหรือค่าเดิม", _MONTH,
                              called="เปิดแท็บไทยในหน้า Macro"),
    "macro.thai_cpi_backup": Dataset("เงินเฟ้อไทย (แหล่งสำรอง)", "BIS", ("macro",), "ไม่มีแหล่งสำรองของเงินเฟ้อไทย", _MONTH,
                                     called="แหล่งหลักของเงินเฟ้อไทยใช้ไม่ได้"),
    "macro.thai_gdp": Dataset("GDP ไทย", "สภาพัฒน์", ("macro",), "GDP ไทยเป็นค่าเดิม", _MONTH,
                              called="เปิดแท็บไทยในหน้า Macro"),
    "macro.thai_output": Dataset("ดัชนีผลผลิตอุตสาหกรรมไทย", "สศอ.", ("macro",), "ดัชนีผลผลิตเป็นค่าเดิม", _MONTH,
                                 called="เปิดแท็บไทยในหน้า Macro"),
    # Single stocks
    "equity.price_history": Dataset("กราฟราคาหุ้นและกลุ่มอุตสาหกรรม", "Yahoo Finance", ("equity", "macro", "roundtable"),
                                    "กราฟราคาและ Sector Rotation ขาดหรือเก่า",
                                    called="เปิดกราฟหุ้นหรือ Sector Rotation"),
    "equity.financials": Dataset("งบการเงินรายบริษัท", "SEC EDGAR และ Yahoo Finance", ("equity", "advisory"),
                                 "หน้างบใช้งบชุดเดิมหรือว่าง", _WEEK,
                                 called="เปิดแท็บงบการเงินของหุ้น"),
    "equity.financials_sec": Dataset("งบจากเอกสารที่ส่ง SEC โดยตรง", "SEC EDGAR", ("equity",),
                                     "งบหุ้นสหรัฐมาจาก Yahoo แทน ซึ่งละเอียดน้อยกว่า", _WEEK,
                                     called="เปิดแท็บงบการเงินของหุ้นสหรัฐ"),
    "equity.revenue_parts": Dataset("รายได้แยกตามธุรกิจ สินค้า และพื้นที่", "SEC EDGAR", ("equity", "arena"),
                                    "การ์ดบริษัทนี้ทำอะไรและผู้แข่ง AI ไม่เห็นว่ารายได้มาจากไหน", _MONTH,
                                    called="เปิดหน้าหุ้นสหรัฐ หรือผู้แข่ง AI อ่านข้อมูลหุ้นก่อนตัดสินใจ"),
    "equity.yearly_accounts": Dataset("งบย้อนหลังสำหรับดูความได้เปรียบในการแข่งขัน", "SEC EDGAR", ("equity",),
                                      "การ์ดบริษัทนี้ทำอะไรไม่มีผลตอบแทนย้อนหลัง หรือใช้ของครั้งก่อน", _MONTH, may_be_empty=True,
                                      called="เปิดหน้าหุ้นสหรัฐ"),
    "equity.results_days": Dataset("วันประกาศผลประกอบการย้อนหลัง", "SEC EDGAR", ("equity",),
                                   "รอบของอัตรากำไรในหน้าหุ้นใช้ผลครั้งก่อน หรือเปิดไม่ได้", _MONTH, may_be_empty=True,
                                   called="เปิดแท็บงบการเงินของหุ้นสหรัฐ"),
    "equity.second_source": Dataset("รายได้ กำไรดำเนินงาน กำไรสุทธิ กระแสเงินสด และจำนวนหุ้นที่ใช้วิเคราะห์ เทียบกับงบที่บริษัทส่งจริง", "SEC EDGAR", ("equity",),
                                    "ผลวิเคราะห์หุ้นตัวที่ไม่ตรงอาจคิดจากตัวเลขผิดหรืองบเก่า (หุ้นไทยไม่มีใน SEC จึงไม่ได้เทียบ)",
                                    timedelta(days=10), owned=True, may_be_empty=True,
                                    called="ครบหนึ่งสัปดาห์ของหุ้นสหรัฐแต่ละตัวที่ถือหรือเคยวิเคราะห์"),
    "equity.accounts_yahoo": Dataset("งบการเงินสำหรับวิเคราะห์หุ้น", "Yahoo Finance", ("equity",),
                                     "บทวิเคราะห์หุ้นคำนวณจากงบไม่ได้", _MONTH,
                                     called="สั่งวิเคราะห์หุ้นด้วย AI"),
    "equity.accounts_sec": Dataset("งบ 4 ไตรมาสล่าสุดจากรายงานที่บริษัทยื่น", "SEC EDGAR", ("equity",),
                                   "บทวิเคราะห์หุ้นใช้งบของ Yahoo ที่ยังไม่มีไตรมาสล่าสุดต่อไป", _MONTH,
                                   called="วิเคราะห์หุ้นสหรัฐที่ Yahoo ยังไม่มีงบไตรมาสล่าสุด"),
    "equity.currency": Dataset("สกุลเงินของงบการเงิน", "Yahoo Finance", ("equity",), "ยืนยันสกุลเงินของงบบางบริษัทไม่ได้", _MONTH,
                               called="ดึงงบของบริษัทที่ยังไม่รู้สกุลเงิน"),
    "equity.splits": Dataset("ประวัติแตกหุ้น", "Yahoo Finance", ("equity",), "กำไรต่อหุ้นย้อนหลังอาจยังไม่ปรับแตกหุ้น", _WEEK, may_be_empty=True,
                             called="เปิดแท็บงบการเงินของหุ้น"),
    "equity.quotes": Dataset("ข้อมูลสรุปรายหุ้น", "Yahoo Finance", ("equity", "advisory", "manager", "macro", "screener"),
                             "P/E และข้อมูลบริษัทขาดหรือเป็นของวันก่อน และระบบอาจไม่รู้จักหุ้นที่ไม่เคยเปิด", _WEEK,
                             called="ค้นหาหรือเปิดหุ้น"),
    "equity.company_store": Dataset("คลังข้อมูลบริษัท", "ไฟล์ในเครื่องนี้", ("equity", "portfolio", "arena"),
                                    "ดึงข้อมูลใหม่ทุกครั้ง และไม่มีของเดิมให้ใช้เมื่อ Yahoo ไม่ตอบ", _WEEK,
                                    called="ค้นหาหรือเปิดหุ้น"),
    "equity.news_yahoo": Dataset("ข่าวรายหุ้น", "Yahoo Finance", ("equity",), "ข่าวหุ้นมาจากแหล่งอื่นเท่านั้น", _WEEK, may_be_empty=True,
                                 called="สั่งวิเคราะห์หุ้นด้วย AI"),
    "equity.news_rss": Dataset("ข่าวรายหุ้นจากหลายสำนัก", "RSS", ("equity",), "ข่าวหุ้นน้อยลง", _WEEK,
                               called="เปิดแท็บข่าวของหุ้น"),
    "equity.estimates": Dataset("ประมาณการกำไรและราคาเป้าหมาย", "Yahoo Finance", ("equity",), "มุมมองนักวิเคราะห์ขาด", _WEEK,
                                called="เปิดหน้าหุ้นรายตัว"),
    "equity.consensus": Dataset("กำไรเทียบคาดการณ์และคำแนะนำนักวิเคราะห์", "Yahoo Finance", ("equity",),
                                "การ์ดมุมมองนักวิเคราะห์ในหน้าหุ้นขาด", _WEEK,
                                called="เปิดหน้าหุ้นรายตัว"),
    "equity.earnings_dates": Dataset("ประวัติวันประกาศงบ", "Yahoo Finance", ("equity",), "ประวัติกำไรเทียบคาดการณ์ขาด", _WEEK, may_be_empty=True,
                                     called="เปิดหน้าหุ้นรายตัว"),
    "equity.insiders": Dataset("ผู้บริหารซื้อขายหุ้น", "Yahoo Finance", ("equity",), "รายการซื้อขายของผู้บริหารไม่ครบ", _WEEK, may_be_empty=True,
                               called="เปิดหุ้นสหรัฐที่ยังไม่มีรายการของผู้บริหารเก็บไว้"),
    "equity.sec_filings": Dataset("เอกสารที่บริษัทส่ง ก.ล.ต. สหรัฐ", "SEC EDGAR", ("equity",), "ข้อมูลผู้บริหารและเอกสารบริษัทขาด", _WEEK,
                                  called="สั่งวิเคราะห์หุ้นด้วย AI"),
    "equity.short_volume": Dataset("ปริมาณขายชอร์ต", "FINRA", ("equity",), "ปริมาณขายชอร์ตขาดหรือเก่า", _WEEK,
                                   called="สั่งวิเคราะห์หุ้นด้วย AI"),
    "equity.options_yahoo": Dataset("ออปชันรายหุ้น", "Yahoo Finance", ("equity",), "ข้อมูลออปชันขาดหรือเก่า", _WEEK,
                                    called="เปิดหน้าหุ้นรายตัว"),
    "equity.transcripts": Dataset("บันทึกประชุมแถลงผลประกอบการ", "StockAnalysis", ("equity",), "ดึงบันทึกประชุมใหม่ไม่ได้", _MONTH, may_be_empty=True,
                                  called="กดดึงบันทึกประชุมในแท็บ Earnings Call"),
    # Funds
    "funds.catalog": Dataset("รายชื่อกองทุนไทย", "Finnomena", ("funds", "portfolio"), "ค้นหากองทุนใหม่ไม่พบ", _WEEK,
                             called="เปิดหรือค้นหากองทุน และข้อมูลที่เก็บไว้หมดอายุ"),
    "funds.nav_history": Dataset("NAV ย้อนหลังของกองทุน", "Finnomena", ("funds", "portfolio"), "กราฟและผลตอบแทนกองทุนเป็นของเดิม", _WEEK,
                                 called="เปิดหรือค้นหากองทุนและข้อมูลที่เก็บไว้หมดอายุ หรือคิดผลงานของพอร์ต"),
    "funds.facts": Dataset("ข้อมูลและค่าธรรมเนียมกองทุน", "Finnomena", ("funds", "portfolio"), "รายละเอียดกองทุนเป็นของเดิมหรือขาด", _MONTH,
                           called="เปิดหรือค้นหากองทุน และข้อมูลที่เก็บไว้หมดอายุ"),
    "funds.holdings": Dataset("สินทรัพย์ที่กองทุนถือ", "Finnomena", ("funds", "portfolio", "screener"),
                              "มองทะลุไปถึงหุ้นในกองทุนได้ไม่ครบ", _MONTH,
                              called="เปิดหรือค้นหากองทุน และข้อมูลที่เก็บไว้หมดอายุ"),
    # News
    "digest.feeds": Dataset("สำนักข่าวที่ติดตาม", "RSS", ("digest", "macro"), "ข่าวจากสำนักที่ขาดจะไม่อยู่ในสรุป", owned=True,
                            called="ถึงรอบดึงข่าวรายชั่วโมง"),
    "digest.channels": Dataset("ช่อง YouTube ที่ติดตาม", "YouTube", ("digest",), "คลิปใหม่จากช่องที่ขาดจะไม่ขึ้น", _WEEK, owned=True,
                               called="เปิดหน้า Daily Digest หรือสั่งค้นหาคลิปใหม่"),
    "digest.videos": Dataset("คำบรรยายคลิป YouTube", "YouTube", ("digest", "manager"), "สรุปคลิปบางคลิปไม่ได้", _MONTH, may_be_empty=True,
                             called="สั่งสรุปคลิป"),
    "digest.articles": Dataset("เนื้อหาบทความเต็ม", "เว็บไซต์ข่าว", ("digest", "manager"), "สรุปบทความบางชิ้นไม่ได้", _MONTH,
                               called="สั่งสรุปบทความหรือสรุปข่าว"),
    # Shared
    "ai.models": Dataset("โมเดล AI", "Google Gemini และผู้ให้บริการสำรอง",
                         ("manager", "roundtable", "equity", "macro", "digest", "portfolio", "advisory"),
                         "งานวิเคราะห์และสรุปด้วย AI ทำไม่ได้หรือใช้โมเดลสำรอง", owned=True,
                         called="สั่งงานที่ใช้ AI"),
    "web.tradingview": Dataset("กราฟฝังในหน้าเว็บ", "TradingView", ("macro", "equity"),
                               "กราฟที่ฝังไว้อาจไม่ขึ้น", checked=False,
                               called="เปิดกราฟ TradingView"),
    "web.notebooklm": Dataset("NotebookLM", "Google", ("equity", "macro", "portfolio"), "ส่งงานเข้า NotebookLM ไม่ได้", checked=False,
                              called="ส่งงานเข้า NotebookLM"),
}

# Keys of the shared cache (ThreadSafeTTLCache) by how they start. True: the rest of the key names a symbol or series.
CACHE_KEYS: Dict[str, Tuple[str, bool]] = {
    "bis:policy_rates": ("macro.policy_rates", False),
    "cboe:commodity_vol": ("macro.volatility", True),
    "cftc:cot": ("macro.positioning", True),
    "crypto:benchmark": ("macro.crypto", False),
    "defillama:stablecoin": ("macro.stablecoins", False),
    "farside:etf": ("macro.etf_flows_farside", True),
    "finra:shortvol": ("equity.short_volume", False),
    "fred:csv": ("macro.fred_csv", True),
    "goldtraders:retail": ("macro.thai_gold", False),
    "hyperliquid": ("macro.crypto_perps", True),
    "mof_th:public_debt": ("macro.thai_debt", False),
    "news:discovery": ("equity.news_rss", True),
    "nyfed:rates": ("macro.money_market", False),
    "ofr:fsi": ("macro.stress", False),
    "polymarket:markets": ("macro.predictions", False),
    "sec:company_tickers_map": ("equity.sec_filings", False),
    "sec:facts": ("equity.sec_filings", True),
    "sec:insider_trades": ("equity.sec_filings", True),
    "sec_th": ("macro.thai_sec", True),
    "settrade": ("macro.thai_market", True),
    "sosovalue:etf": ("macro.etf_flows_soso", True),
    "thaibma:gov_curve": ("macro.thai_bonds", False),
    "treasury": ("macro.treasury", True),
    "yahoo:consensus": ("equity.consensus", True),
    "yahoo:options": ("equity.options_yahoo", True),
}


def dataset_of_cache_key(key: str) -> Optional[Tuple[str, str]]:
    """(dataset, item) of a shared cache key, or None for a cache that holds no outside source."""
    for prefix, (dataset, has_item) in CACHE_KEYS.items():
        if key == prefix or key.startswith(prefix + ":"):
            return dataset, key[len(prefix) + 1:] if has_item else ""
    return None


def missing_is_an_answer(dataset: str) -> bool:
    """Whether "not found" only means the source has nothing under that name, as for a symbol someone typed.

    Elsewhere the app itself chose the address, so "not found" means the address is wrong or gone.
    """
    return not dataset.startswith("macro.") and dataset not in ("digest.feeds", "digest.channels")
