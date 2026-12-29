from core.equity_analytics.income_flow import YearlyReport
from core.prompt_harness import get_harness
from tools.market.adapters import company_profile_adapter as adapter
from tools.market.adapters.company_profile_adapter import CompanyProfileSource, FileCompanyProfileStore, checked_summary

BUSINESS = "Test Co. sells 40 kinds of goods through four segments."
THAI = "Test Co. ขายสินค้าทดสอบให้ร้านค้าทั่วประเทศ"


def test_a_summary_is_used_only_when_its_numbers_are_those_of_the_company():
    assert checked_summary(f"{THAI}\n40 ชนิด ผ่าน 4 กลุ่มธุรกิจ", BUSINESS) == f"{THAI} 40 ชนิด ผ่าน 4 กลุ่มธุรกิจ"
    assert checked_summary(f"{THAI} 55 ชนิด", BUSINESS) == ""
    assert checked_summary("Test Co. sells goods.", BUSINESS) == ""
    assert checked_summary(THAI * 30, BUSINESS) == ""


def test_the_description_reaches_the_model_as_data(monkeypatch):
    seen = []

    class Model:
        def invoke(self, prompt):
            seen.append(prompt)
            return type("Reply", (), {"content": [{"text": THAI if len(seen) > 1 else "77"}]})()

    monkeypatch.setattr(adapter, "get_llm", lambda *a, **k: Model())
    assert adapter.ask_in_thai(BUSINESS) == THAI
    assert len(seen) == 2 and BUSINESS in seen[0] and "{{" not in seen[0]
    assert get_harness("company_summary").audit_skill_integrity() == []


def test_source_passes_on_what_the_readers_say():
    source = CompanyProfileSource(lambda s: {"industry": "Tools", "longBusinessSummary": BUSINESS}, lambda s: {s[0]: YearlyReport({}, "")}, lambda s: [s], str)
    assert source.business("T01") == ("Tools", BUSINESS) and source.report("T01") == YearlyReport({}, "")


def test_profiles_are_kept_in_files(tmp_path):
    store = FileCompanyProfileStore(tmp_path / "new")
    assert store.load("CON") is None
    store.save("CON", {"summary_th": THAI})
    assert store.load("CON") == {"summary_th": THAI}
    (tmp_path / "new" / "_CON.json").write_text("{", encoding="utf-8")
    assert store.load("CON") is None
