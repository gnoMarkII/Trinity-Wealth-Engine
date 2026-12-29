from datetime import date

import pytest

from core.arena.headlines import is_about, worth_reading

NAME = "Testwell Holdings, Inc."


def chosen(*titles, most=3):
    return [t for _, t in worth_reading([(date(2027, 1, 20 - i), t) for i, t in enumerate(titles)], "TWL", NAME, most)]


def test_news_of_the_company_stays_and_the_rest_goes():
    news = ["Testwell to Buy Samplex, Adding a Drug", "Testwell names a new finance chief"]
    noise = [
        "Is Testwell Stock a Buy?", "TWL Jun 2027 50.000 call (TWL270617C00050000) Stock Price, News, Quote", "3 Stocks to Watch: TWL",
        "TWL vs. OTH: a comparison", "Testwell Inc. Market Cap - NYSE:TWL", "Otherco opens a plant",
    ]
    assert chosen(noise[0], news[0], *noise[1:], news[1]) == news


def test_a_story_is_told_once_and_only_the_latest_are_kept():
    assert chosen("Testwell Buys Samplex For Cash", "Samplex Bought By Testwell For Cash", "Testwell opens plant") == [
        "Testwell Buys Samplex For Cash", "Testwell opens plant",
    ]
    assert chosen("Testwell opens plant", "Testwell cuts jobs", most=1) == ["Testwell opens plant"]


@pytest.mark.parametrize("title, symbol, name, about", [
    ("First Samples Bank raises payout", "FSB", "First Samples Corporation", True),
    ("First quarter was strong everywhere", "FSB", "First Samples Corporation", False),
    ("Testobras finds oil", "TOB", "Testoleo Brasileiro S.A. - Testobras", True),
    ("A plan for all", "A", "Samplent Technologies", False),
    ("Samplent (A) opens plant", "A", "", True),
])
def test_whom_a_title_is_about(title, symbol, name, about):
    assert is_about(title, symbol, name) is about
