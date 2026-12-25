"""Two trades on one day must count in the order they happened, or the average cost is wrong."""
from datetime import datetime
from decimal import Decimal

import pytest

from tools.portfolio.adapters.arr_gold.arr_gold_parser_adapter import ArrGoldParserAdapter
from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter
from tools.portfolio.services.batch_trade_import_service import BatchTradeImportService

MAIL = """<p>[{verb}ทองคำ 99.99%] วันที่ทำรายการ {at} เลขที่อ้างอิง: {ref} ราคา{verb}หน่วยละ {price} USD
น้ำหนักทองคำ {units} (Oz) คิดเป็นจำนวนเงิน {amount} USD</p>"""


def mail(verb, at, ref, price, units, amount):
    [item] = ArrGoldParserAdapter().parse_trade_html(
        MAIL.format(verb=verb, at=at, ref=ref, price=price, units=units, amount=amount)
    )
    return item.model_copy(update={"exchange_rate": Decimal("32")})


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path / "vault"))
    return MarkdownVaultRepositoryAdapter()


def test_gold_sold_before_a_purchase_on_the_same_day_leaves_the_new_cost_alone(repo):
    opening = mail("ซื้อ", "2025-04-30 09:00:00", "B1", "2,000.00", "0.5", "1,000.00")
    bought = mail("ซื้อ", "2025-09-26 10:47:04", "B2", "3,700.00", "1", "3,700.00")
    sold = mail("ขาย", "2025-09-26 10:10:10", "S1", "3,600.00", "0.5", "1,800.00")
    service = BatchTradeImportService(repo=repo)

    state = service.execute_batch_import([opening, bought, sold], "default")  # the mailbox lists the purchase first

    rows = {r["Confirmation_No"]: r for r in repo.read_trade_log("default")}
    assert datetime.fromisoformat(rows["S1"]["Timestamp"]) < datetime.fromisoformat(rows["B2"]["Timestamp"])
    assert rows["S1"]["Realized_PnL_THB"] == "25600.00"  # (1,800 - 1,000) x 32
    [gold] = [h for h in state.holdings if h.symbol == "GOLD-99.99"]
    assert (gold.units, gold.avg_cost_usd) == (1.0, 3700.0)

    service.execute_batch_import([bought, sold], "default")
    assert len(repo.read_trade_log("default")) == 3
