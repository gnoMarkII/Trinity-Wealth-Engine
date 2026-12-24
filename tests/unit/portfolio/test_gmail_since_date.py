"""A start date must reach Gmail: without it every old confirmation is read again."""
import pytest

from tools.portfolio.adapters.dime.gmail_imap_adapter import GmailImapSourceAdapter


class FakeMail:
    def __init__(self):
        self.asked = []

    def select(self, *_, **__):
        return "OK", []

    def uid(self, command, *args):
        self.asked.append(args[-1])
        return "OK", [b""]

    def close(self): ...

    def logout(self): ...


@pytest.mark.parametrize("search", ["search_dime_emails", "search_wealthx_emails", "search_arr_gold_emails"])
def test_the_start_date_is_part_of_the_search(monkeypatch, search):
    mail = FakeMail()
    adapter = GmailImapSourceAdapter(username="user@example.com", password="x")
    monkeypatch.setattr(adapter, "_get_connection", lambda: mail)
    assert getattr(adapter, search)(since_date="2026-12-01") == []
    assert mail.asked[0].endswith("SINCE 01-Dec-2026)")
