"""Stops private data and secrets from reaching git.

    python scripts/check_private_data.py --staged   # what is about to be committed (git hook)
    python scripts/check_private_data.py --all      # every tracked file (CI, before a push)

Three things count as private: the words in data/private_words.txt (one per line, never
committed), the secrets in .env, and anything shaped like a key, phone number, personal email,
Thai ID or labelled account number. Findings name the file and line, never the value itself.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Iterator

WORDS_FILE = "data/private_words.txt"
MIN_SECRET_LENGTH = 8
# Package hashes and recorded public market data are full of digits that look like phone numbers
NO_SHAPE_CHECK = ("uv.lock", "web/package-lock.json", "tests/fixtures/terminal_v2/")
# Samples written like these are plainly made up
MADE_UP = re.compile(r"123456|2345678|2345-?67890|234-5678|0000000|0{5,}\d|99999|dummy|example|^you(?:r_?email)?@", re.I)

SHAPES = {
    "API key": re.compile(
        r"AIza[\w-]{30,}|\bsk-[\w-]{20,}|\bgh[pousr]_\w{30,}|\bgithub_pat_\w{30,}|\bAKIA[0-9A-Z]{16}\b"
        r"|\bxox[abp]-[\w-]{10,}|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"
    ),
    "phone number": re.compile(r"(?<![\d.])0[689]\d-?\d{3}-?\d{4}(?![\d.])"),
    "personal email": re.compile(r"[\w.+-]+@(?:gmail|hotmail|outlook|yahoo|icloud)\.\w+", re.I),
    "Thai ID": re.compile(r"(?<![\d-])\d-\d{4}-\d{5}-\d{2}-\d(?![\d-])"),
    "account number": re.compile(
        r"(?:Account No|Unit Holder Number|Member (?:ID|Code)|เลขที่สัญญา|เลขที่บัญชี|รหัสสมาชิก|รหัส/ชื่อสมาชิก)"
        r"[^\d\n]{0,40}(\d[\d-]{6,})",
        re.I,
    ),
}


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], capture_output=True, check=True)
    return done.stdout.decode("utf-8", "replace")


def main_checkout() -> Path:
    """The folder that holds .env and data/, also when run from a linked worktree."""
    return Path(git("rev-parse", "--path-format=absolute", "--git-common-dir").strip()).parent


def private_words(root: Path) -> list[str]:
    lines = (root / WORDS_FILE).read_text(encoding="utf-8-sig").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def env_secrets(root: Path) -> list[str]:
    path = root / ".env"
    if not path.exists():
        return []
    found = re.findall(
        r"^\s*(?:export\s+)?\w*(?:KEY|TOKEN|SECRET|PASS|WEBHOOK)\w*\s*=\s*(.+?)\s*$",
        path.read_text(encoding="utf-8", errors="replace"),
        re.M,
    )
    return [v for v in (value.strip("'\"") for value in found) if len(v) >= MIN_SECRET_LENGTH]


def staged_lines() -> Iterator[tuple[str, int, str]]:
    """Added lines only, so an old finding does not block unrelated work."""
    path, number, in_header = "", 0, False
    diff = git("-c", "core.quotepath=false", "diff", "--cached", "-U0", "--no-color", "--no-ext-diff",
               "--no-renames", "--src-prefix=a/", "--dst-prefix=b/")
    for line in diff.split("\n"):
        if line.startswith("diff --git "):
            in_header = True
        elif in_header and line.startswith("+++ "):
            path = line[6:].rstrip("\t\r")
            yield path, 0, path
        elif line.startswith("@@"):
            in_header = False
            number = int(re.search(r"\+(\d+)", line).group(1))  # type: ignore[union-attr]
        elif not in_header and line.startswith("+"):
            yield path, number, line[1:]
            number += 1


def tracked_lines() -> Iterator[tuple[str, int, str]]:
    root = Path(git("rev-parse", "--show-toplevel").strip())
    for path in filter(None, git("ls-files", "-z").split("\0")):
        yield path, 0, path
        file = root / path
        if not file.is_file():
            continue
        content = file.read_bytes()
        if b"\0" in content[:8000]:
            continue
        for number, line in enumerate(content.decode("utf-8", "replace").split("\n"), 1):
            yield path, number, line


def findings(lines: Iterable[tuple[str, int, str]], words: list[str], secrets: list[str]) -> Iterator[str]:
    lowered = [word.lower() for word in words]
    for path, number, line in lines:
        where = f"{path}:{number}" if number else f"{path} (file name)"
        low = line.lower()
        if any(word in low for word in lowered):
            yield f"{where} | word from {WORDS_FILE}"
        if any(secret in line for secret in secrets):
            yield f"{where} | secret from .env"
        if path.startswith(NO_SHAPE_CHECK):
            continue
        for label, shape in SHAPES.items():
            if any(not MADE_UP.search(m.group(m.lastindex or 0)) for m in shape.finditer(line)):
                yield f"{where} | {label}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--all", action="store_true")
    args = parser.parse_args()

    root = main_checkout()
    words: list[str] = []
    if (root / WORDS_FILE).exists():
        words = private_words(root)
    elif args.staged:
        print(f"[PRIVATE DATA] | {root / WORDS_FILE} is missing | create it, one private word per line")
        return 1

    found = list(findings(staged_lines() if args.staged else tracked_lines(), words, env_secrets(root)))
    for item in found:
        print(f"[PRIVATE DATA] | {item}")
    if found:
        print(f"[PRIVATE DATA] | {len(found)} found | use made-up details such as 1234567 instead")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
