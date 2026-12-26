"""Private data must stop a commit, and the message must not repeat it.

The samples are put together from pieces so that this file passes the check itself.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.check_private_data import findings

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "check_private_data.py"


def check(line, words=(), secrets=(), path="a.py"):
    return list(findings([(path, 7, line)], list(words), list(secrets)))


@pytest.mark.parametrize("line", [
    "AIza" + "Sy" + "Q" * 33,
    "call 08" + "7-745-9081",
    "someone" + "@gmail.com",
    "3-1019" + "-04417-52-8",
    "เลขที่สัญญา (Account No.) : 0044" + "17208-2",
])
def test_real_looking_data_is_found_without_repeating_it(line):
    found = check(line)
    assert len(found) == 1
    assert found[0].startswith("a.py:7 | ")
    assert line not in found[0]


@pytest.mark.parametrize("line", ["081-234-5678", "Account No. 1234567890", "you@gmail.com", "price 0.0812345678"])
def test_made_up_samples_pass(line):
    assert check(line) == []


def test_private_words_ignore_case_and_apply_to_every_file():
    assert check("Dear SOMCHAI", words=["somchai"], path="uv.lock") == ["uv.lock:7 | word from data/private_words.txt"]
    assert check("token=abcdefgh99", secrets=["abcdefgh99"]) == ["a.py:7 | secret from .env"]


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8")

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "private_words.txt").write_text("# note\nสมหญิง\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("data/\n", encoding="utf-8")
    return tmp_path, git


def run(cwd, mode):
    return subprocess.run([sys.executable, "-X", "utf8", str(SCRIPT), mode], cwd=cwd, capture_output=True, text=True, encoding="utf-8")


def test_staged_check_reads_only_added_lines(repo):
    root, git = repo
    (root / "old.txt").write_text("สมหญิง\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "before the check")
    (root / "old.txt").write_text("สมหญิง\nfine\n", encoding="utf-8")
    git("add", ".")
    assert run(root, "--staged").returncode == 0
    assert run(root, "--all").returncode == 1

    (root / "new.txt").write_text("ok\nคุณสมหญิง\n", encoding="utf-8")
    git("add", ".")
    result = run(root, "--staged")
    assert result.returncode == 1
    assert "new.txt:2" in result.stdout
    assert "สมหญิง" not in result.stdout


def test_a_missing_word_list_stops_the_commit(repo):
    root, _ = repo
    shutil.rmtree(root / "data")
    assert run(root, "--staged").returncode == 1
