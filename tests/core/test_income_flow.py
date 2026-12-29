"""The companies here are made up."""
from decimal import Decimal as D

from core.equity_analytics.income_flow import Line, income_flow

PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"


def line(tag, amount, *parts, before=None, sign=1, label=""):
    return Line(tag, label or tag, None if amount is None else D(amount), None if before is None else D(before), sign, parts)


def less(tag, amount, *parts, **more):
    return line(tag, amount, *parts, sign=-1, **more)


def statement(costs=None, operating=300, other=20, tax=70, net=250):
    costs = costs or less("CostsAndExpenses", 700, line("CostOfRevenue", 500, before=400), line("Shipping", 200, before=250))
    return line("NetIncomeLoss", net, line(PRETAX, 320, line("OperatingIncomeLoss", operating, line("Revenues", 1000, before=800), costs), line("Other", other)), less("IncomeTaxExpenseBenefit", tax), before=200)


def flow(*trees, revenue=1000, own_profit=None):
    found = income_flow(trees, D(revenue), "USD", "2026-12-31", own_profit)
    if found:
        amount = found.revenue
        for stage in found.stages:
            amount += sum(item.amount for item in stage.items)
            assert amount == stage.amount
    return found


def seen(found):
    return {s.kind: [(i.kind or i.label, i.amount) for i in s.items] for s in found.stages}


def test_every_stage_follows_from_the_one_before():
    found = flow(statement())
    assert seen(found) == {"operating": [("cost", -500), ("Shipping", -200)], "net": [("tax", -70), ("Other", 20)]}
    assert (found.revenue_change_pct, found.stages[-1].change_pct) == (25, 25)
    assert [i.change_pct for i in found.stages[0].items] == [25, -20]


def test_a_cost_the_name_would_miss_is_there():
    costs = less("CostsAndExpenses", 700, line("CostOfGoodsAndServicesSold", 100), line("Claims", 600))
    assert seen(flow(statement(costs)))["operating"] == [("Claims", -600), ("cost", -100)]


def test_what_the_parts_of_a_total_lack_is_named_or_the_total_stays_whole():
    def with_shipping(amount):
        return seen(flow(statement(less("CostsAndExpenses", 700, line("CostOfRevenue", 500), line("Shipping", amount)))))["operating"]

    assert with_shipping(185) == [("cost", -500), ("Shipping", -185), ("rest", -15)]
    assert with_shipping(100) == [("CostsAndExpenses", -700)]


def test_a_statement_that_does_not_lead_to_its_profit_is_not_used():
    assert flow(statement(other=5)) is None
    assert flow(statement(other=12)).stages[1].items[-1].amount == 8
    assert flow(statement(), revenue=1200) is None  # the tree has only part of the revenue
    assert flow(statement(), revenue=0) is None
    assert flow(line("EarningsPerShareBasic", 1, line("Revenues", 1000))) is None


def test_the_profit_is_found_inside_a_larger_tree():
    larger = line("ComprehensiveIncomeNetOfTax", 260, line("OtherComprehensiveIncomeLossNetOfTax", 10), statement())
    assert flow(line("EarningsPerShareBasic", 1), larger).stages[-1].amount == 250


def test_a_statement_filed_as_two_trees_is_joined():
    whole = statement()
    top = line("NetIncomeLoss", 250, line(PRETAX, 320), less("IncomeTaxExpenseBenefit", 70))
    assert seen(flow(top, whole.parts[0])) == seen(flow(whole))


def test_a_loss_and_a_year_after_one_have_no_percentage():
    costs = less("CostsAndExpenses", 1100, line("CostOfRevenue", 1000), line("Shipping", 100))
    loss = line("NetIncomeLoss", -100, line("OperatingIncomeLoss", -100, line("Revenues", 1000), costs, before=50), before=-10)
    found = flow(loss)
    assert [(s.kind, s.amount, s.change_pct) for s in found.stages] == [("operating", -100, None), ("net", -100, None)]


def test_a_cost_that_was_an_income_has_no_percentage():
    before = less("CostsAndExpenses", 700, line("CostOfRevenue", 500, before=1), line("Shipping", 200, before=-5))
    assert [i.change_pct for i in flow(statement(before)).stages[0].items] == [None, None]


def test_the_share_of_others_in_the_subsidiaries_is_taken_out():
    whole = line("ProfitLoss", 250, *statement().parts)
    for tag in ("NetIncomeLoss", "ProfitLossAttributableToOwnersOfParent"):
        found = flow(whole, own_profit=line(tag, 210, before=150))
        assert (found.stages[-1].amount, found.stages[-1].change_pct) == (210, 40) and ("minority", -40) in seen(found)["net"]
    # The others can also bear a loss, and leave more to the shareholders
    found = flow(whole, own_profit=line("NetIncomeLoss", 290))
    assert found.stages[-1].amount == 290 and ("minority", 40) in seen(found)["net"]
    assert flow(whole).stages[-1].amount == flow(whole, own_profit=line("NetIncomeLoss", 250)).stages[-1].amount == 250


def bank(*more, fees=400):
    interest = line("InterestIncomeExpenseAfterProvision", 550, line("InterestIncomeExpenseNet", 600, before=500), less("Provision", 50))
    pretax = line(PRETAX, 550 + fees - 650, interest, line("NoninterestIncome", fees, *more, before=300), less("NoninterestExpense", 650))
    return line("NetIncomeLoss", fees - 160, pretax, less("IncomeTaxExpenseBenefit", 60))


def test_the_revenue_of_a_bank_is_its_interest_and_its_fees():
    for tree, tagged in ((bank(), 0), (bank(line("RevenueFromContractWithCustomerExcludingAssessedTax", 120)), 120)):
        found = flow(tree, revenue=tagged)
        assert (found.revenue, found.revenue_change_pct) == (1000, 25)
        assert seen(found) == {"pretax": [("NoninterestExpense", -650), ("Provision", -50)], "net": [("tax", -60)]}
    # Its own name for the revenue counts first
    own = line("NetIncomeLoss", 240, line(PRETAX, 300, line("Revenues", 950, line("InterestIncomeExpenseNet", 600), line("NoninterestIncome", 400)), less("NoninterestExpense", 650)), less("IncomeTaxExpenseBenefit", 60))
    assert flow(own, revenue=950).revenue == 950


def test_sales_without_a_line_for_all_of_them_are_added_up():
    operating = line(
        "ProfitLossFromOperatingActivities", 330, line("RevenueFromSaleOfGoods", 600, before=500), line("RevenueFromRenderingOfServices", 400, before=300),
        line("RevenueFromInterest", 30), less("CostOfSales", 700),
    )
    found = flow(line("ProfitLoss", 330, operating), revenue=0)
    assert (found.revenue, found.revenue_change_pct, found.stages[-1].amount) == (1000, 25, 330)
    assert ("RevenueFromInterest", 30) in seen(found)["operating"]


def test_contracts_can_be_a_little_more_than_the_revenue_but_a_part_is_not_all_of_it():
    assert flow(statement(), revenue=1020).revenue == 1000
    assert flow(statement(), revenue=1200) is None


def test_a_note_that_splits_the_profit_by_country_is_not_the_statement():
    whole = statement()
    note = line(PRETAX, 320, line("Domestic", 200), line("Foreign", 120))
    assert flow(line("NetIncomeLoss", 250, line(PRETAX, 320), less("IncomeTaxExpenseBenefit", 70)), note, whole.parts[0]).revenue == 1000


def test_only_the_largest_lines_are_named():
    costs = less("CostsAndExpenses", 700, *(line(f"Cost{i:02}", 60) for i in range(11)), line("Cost11", 38), line("Tiny", 2))
    items = flow(statement(costs)).stages[0].items
    assert len(items) == 9 and items[-1].kind == "rest" and items[-1].amount == -220


def test_a_gross_profit_is_shown_when_the_company_reports_one():
    gross = line("GrossProfit", 500, line("Revenues", 1000), less("CostOfRevenue", 500))
    tree = line("NetIncomeLoss", 300, line("OperatingIncomeLoss", 300, gross, less("SellingGeneralAndAdministrativeExpense", 200)))
    assert seen(flow(tree)) == {"gross": [("cost", -500)], "operating": [("selling_admin", -200)], "net": []}
