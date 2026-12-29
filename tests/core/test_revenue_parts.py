from decimal import Decimal as D

from core.equity_analytics.revenue_parts import RevenueFact, revenue_parts


def facts(total=1000, **kinds):
    found = [RevenueFact({}, "", D(total))]
    for kind, parts in kinds.items():
        found += [RevenueFact({kind: name}, name, D(amount)) for name, amount in parts.items()]
    return found


def test_parts_are_percent_of_revenue_with_the_rest_named():
    assert revenue_parts(facts(segment={"Small": 250, "Big": 700})) == {
        "segment_pct.Big": 70, "segment_pct.Small": 25, "segment_pct.other or not split": 5,
    }


def test_a_total_of_other_parts_is_left_out():
    found = revenue_parts(facts(product={"Ads": 700, "Search": 500, "Video": 200, "Devices": 300}))
    assert found == {"product_pct.Search": 50, "product_pct.Devices": 30, "product_pct.Video": 20}


def test_a_country_inside_its_region_is_left_out():
    assert revenue_parts(facts(place={"North America": 600, "United States": 550, "Asia": 400})) == {"place_pct.North America": 60, "place_pct.Asia": 40}


def test_what_does_not_add_up_is_not_shown():
    assert revenue_parts(facts(segment={"A": 900, "B": 800, "C": 750})) == {}
    assert revenue_parts(facts(segment={"A": 300, "B": 100})) == {}
    assert revenue_parts([RevenueFact({"segment": "A"}, "A", D(5))]) == {}  # no revenue of the whole


def test_products_told_segment_by_segment_are_added_up():
    inside = [RevenueFact({"product": p, "segment": s}, p, D(a)) for p, s, a in (("Gas", "X", 300), ("Gas", "Y", 100), ("Power", "X", 600))]
    assert revenue_parts([*facts(), *inside]) == {"product_pct.Power": 60, "product_pct.Gas": 40}


def test_the_same_split_is_shown_once_and_one_business_is_said_so():
    same = {"A": 600, "B": 400}
    assert set(revenue_parts(facts(segment=same, product=same))) == {"segment_pct.A", "segment_pct.B"}
    assert revenue_parts(facts(segment={"Lime": 1000})) == {"segment_pct.Lime": 100}
    assert revenue_parts(facts(segment={"Reportable": 1000})) == {}


def test_only_the_largest_are_named():
    found = revenue_parts(facts(product={f"P{i}": 100 for i in range(10)}))
    assert len(found) == 7 and found["product_pct.other or not split"] == 40


def test_two_parts_of_the_same_name_count_as_one():
    facts = [RevenueFact({}, "", D(1000))] + [
        RevenueFact({"product": member}, label, D(amount))
        for member, label, amount in (("A", "Long name", 300), ("B", "Long name", 200), ("C", "Shoes", 500))
    ]
    assert revenue_parts(facts) == {"product_pct.Long name": 50, "product_pct.Shoes": 50}
