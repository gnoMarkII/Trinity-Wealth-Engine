"""Stands in for the AI and for the source of full data. Answers are made from what the contestant is shown."""
from decimal import Decimal as D
import json
import threading

from application.arena.packet_builder import MACRO_SERIES, SECTOR_OF_FUND
from application.arena.ports import AiSetup, AiUnavailableError, ResearchUnavailableError
from core.arena.stock_card import NO_DATA, NO_MOAT, Research

SCHOOLS = ("value", "growth", "quality", "macro")
MACRO = {
    "numbers": {name: {"value": D("17.4"), "date": "2027-01-01"} for name, _ in MACRO_SERIES.values()},
    "report": {"date": "2027-01-01", "regime_probabilities_pct": {}, "main_risks": []},
    "sectors": {"date": "2027-01-01", "against_sp500": [
        {"sector": s, "stage": "leading", "excess_1m_pts": D(1), "excess_3m_pts": D(2)} for s in SECTOR_OF_FUND.values()
    ]},
    "events": [{"date": "2027-01-13", "event": "CPI", "importance": "high"}],
}


class FakeResearch:
    def __init__(self):
        self.asked = []
        self.down = False
        self.missing = set()
        self.clock = None
        self.written_on = None  # a function; without it the report is always of today
        self.refreshes = 0
        self.on_refresh = lambda: None
        self.published = {}  # by stock: the reports a source would show now
        self.reports_asked = 0
        self.roic = D(10)
        self.macro_days = []
        self.macro_without = {}  # parts to show otherwise

    def fetch(self, symbols):
        if self.down:
            raise ResearchUnavailableError("no data")
        self.asked += symbols
        return {
            s: Research(
                {"roic_pct": self.roic, "beta": D("1.1")}, topics={"valuation": {"base_target_usd": D(123)}}, as_of="2027-01-01",
                industry="Test Makers", business=f"{s} sells 40 kinds of test goods to shops.",
                revenue_parts={"segment_pct.Test shops": D(70), "segment_pct.other or not split": D(30)}, revenue_year="2026-12-31",
                headlines=[{"date": "2026-12-30", "title": f"{s} buys a maker of test goods"}],
            )
            for s in symbols if s not in self.missing
        }

    def economy_written_on(self):
        return self.written_on() if self.written_on else self.clock().date()

    def refresh_economy(self, still_here):
        self.refreshes += 1
        still_here()
        self.on_refresh()

    def reports(self, symbols, since):
        self.reports_asked += 1
        if self.down:
            raise ResearchUnavailableError("no data")
        return {s: found for s in symbols if (found := [r for r in self.published.get(s, []) if r.day >= since])}

    def background(self, symbol, has_report):
        return {"headlines": [{"date": "2027-01-05", "title": f"{symbol} in the news"}]}

    def macro(self, today, max_age):
        self.macro_days.append(today)
        found = {**MACRO, **self.macro_without}
        if found["sectors"]:  # made with the report
            found["sectors"] = {**found["sectors"], "date": today.isoformat()}
        return found


def cites():
    return [{"name": "roic_pct", "value": 10}, {"name": "beta", "value": 1.1}]


def replies(data, convinced=()):
    """To every objection; `convinced` holds the stocks given in for."""
    return [
        {"symbol": a["symbol"], "school": a["school"], "text": "คำตอบ", "cites": cites()[:1], "convinced": a["symbol"] in convinced}
        for a in data["must_answer"]
    ]


def moat(card):
    if card["business"] == NO_DATA:
        return NO_MOAT
    return {"moat": "narrow", "moat_from": ["brand"], "moat_why": "ร้านค้าเลือกของ 40 แบบจากยี่ห้อนี้", "moat_cites": cites()}


class FakeAi:
    """`replace` maps (school, task) to answers given instead, one after another; an exception is raised."""

    def __init__(self):
        self.calls = []  # (school, task, data as sent, answer being corrected)
        self.replace = {}
        self.down = set()  # schools
        self.on_call = lambda school, task: None
        self._lock = threading.Lock()

    def setup(self):
        return AiSetup("model-a", {f"{name}.md": f"about {name}" for name in ("common", "value", "growth", "draft", "event")})

    def ask(self, setup, school, task, data, rejected=None):
        sent = json.dumps(data, ensure_ascii=False, default=float)
        with self._lock:
            self.calls.append((school, task, sent, rejected))
            waiting = self.replace.get((school, task))
            special = waiting.pop(0) if waiting else None
        self.on_call(school, task)
        if school in self.down:
            raise AiUnavailableError("down", "ตรวจงบ AI")
        if isinstance(special, Exception):
            raise special
        usual = getattr(self, f"_{task}")(school, json.loads(sent))
        return (special(usual) if callable(special) else usual if special is None else special), "model-a-001"

    def count(self, task=None, school=None):
        return sum(task in (None, t) and school in (None, s) for s, t, _, _ in self.calls)

    def _shortlist(self, school, data):
        first = SCHOOLS.index(school) * 10
        symbols = sorted(row[0] for row in data["table"]["rows"])
        return {"symbols": (symbols[first:] + symbols[:first])[: data["wanted"]["stocks"]]}

    def _notes(self, school, data):
        return {
            "notes": [{"symbol": c["symbol"], "for": "good", "against": "bad", "news": "ซื้อกิจการเพิ่ม", "view": "maybe", **moat(c)} for c in data["cards"]],
            "open": [{"symbol": c["symbol"], "topic": "valuation"} for c in data["cards"]],
        }

    def _book(self, school, data, weight=8):
        symbols = [p["symbol"] for p in data["your_draft"]] if "your_draft" in data else sorted(row[0] for row in data["table"]["rows"])[:12]
        return {
            "picks": [{"symbol": s, "weight_pct": weight, "reason": f"เหตุผลของ {school}", "cites": cites()} for s in symbols],
            "favourite": symbols[SCHOOLS.index(school) * 3],
        }

    def _draft(self, school, data):
        return {**self._book(school, data), "tease": f"แซวจาก {school}"}

    def _comment(self, school, data):
        return {"comments": [
            {"symbol": s["symbol"], "stance": "for", "text": f"ความเห็นของ {school}", "cites": cites()[:1]} for s in data["stocks"]
        ]}

    def _event(self, school, data):
        touched = [{"symbol": p["symbol"], "effect": "none", "how": ""} for p in data["your_portfolio"]]
        return {"touched": touched, "changes": [], "why": "เหตุผลเดิมยังอยู่"}

    def _final(self, school, data):
        return {"replies": replies(data), "keep_draft": True, "picks": [], "favourite": "", "changes": []}
