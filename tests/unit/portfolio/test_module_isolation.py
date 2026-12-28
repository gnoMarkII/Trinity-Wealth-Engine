"""A test that works on fresh copies of the portfolio modules must not leave them to the next one."""
import sys

import tools
import tools.portfolio
import tools.portfolio.trading as trading


def test_the_first_test_gets_its_own_copies(isolated_portfolio):
    assert isolated_portfolio.trading is sys.modules["tools.portfolio.trading"] is not trading


def test_the_next_test_finds_the_modules_it_imported():
    assert sys.modules["tools.portfolio.trading"] is trading
    assert tools.portfolio is sys.modules["tools.portfolio"] and tools.portfolio.trading is trading
