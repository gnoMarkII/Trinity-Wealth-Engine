"""An AI is told in words whether a company has net cash or net debt. All figures are made up."""
import json

import pytest

from application.equity.refresh_workflow import sanitize_quant_payload_for_llm
from core.equity_analytics.net_position import net_position


@pytest.mark.parametrize("figure, told", [
    (5.0, ("net_cash", 5.0)), (-5.0, ("net_debt", 5.0)), (0.0, ("net_cash", 0.0)), (None, ("net_cash", None)),
])
def test_the_name_says_which_it_is_and_the_size_has_no_sign(figure, told):
    assert net_position(figure) == told


@pytest.mark.parametrize("figure, named, other", [(-8.5e9, "net_debt", "net_cash"), (8.5e9, "net_cash", "net_debt")])
def test_the_writer_of_the_analysis_gets_one_name_only(figure, named, other):
    given = {"reverse_dcf_result": {"enterprise_value": 1.0, "net_cash_debt": figure, "equity_value": 2.0}}
    payload = sanitize_quant_payload_for_llm(given)
    assert payload["reverse_dcf_result"] == {"enterprise_value": 1.0, named: 8.5e9, "equity_value": 2.0}
    assert other not in json.dumps(payload)
    assert given["reverse_dcf_result"]["net_cash_debt"] == figure  # what is saved stays as it was


def test_a_missing_figure_is_not_named_as_cash():
    payload = sanitize_quant_payload_for_llm({"reverse_dcf_result": {"net_cash_debt": None}})
    assert payload["reverse_dcf_result"] == {"net_cash_debt": None}
