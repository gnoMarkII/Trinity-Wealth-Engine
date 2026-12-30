"""Prove that a change of code changes no figure of the stock analysis. No AI, and nothing is written to the vault.

  record   Ask the outside once and keep its answers with the result (needs the network).
           .venv\\Scripts\\python scripts/replay_equity_calculation.py record --tickers AAPL TSM PTT.BK
           A stock that is kept already is left as it is. The SEC is slow: about 20 stocks a minute.
  check    Work everything out again from the kept answers, without the network, and compare every field.
           .venv\\Scripts\\python scripts/replay_equity_calculation.py check
  accept   Like check, and the new results become the ones to compare with. After a change that was meant to move figures.

The answers stay in data/equity_replay/, outside git. --part 1/3 takes every third stock, to run three at the same time.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

FOLDER = ROOT / "data" / "equity_replay"


def _close_the_outside() -> list[str]:
    """Refuse the network, databases and the vault from here on. The list names every try, as a caller may hide the error."""
    import curl_cffi
    from tools.archivist.core import VAULT_PATH

    tried: list[str] = []
    vault = os.path.abspath(VAULT_PATH).lower()

    def refuse(what: str) -> None:
        tried.append(what)
        raise RuntimeError(f"closed while a recording is checked: {what}")

    def guard(event: str, args: tuple) -> None:
        if event == "socket.getaddrinfo" or event == "socket.connect" and "127.0.0.1" not in str(args[1]):
            refuse(f"network {args[0] if event == 'socket.getaddrinfo' else args[1]}")
        elif event == "sqlite3.connect":
            refuse(f"database {args[0]}")
        elif event == "open" and isinstance(args[0], (str, os.PathLike)) and os.path.abspath(args[0]).lower().startswith(vault):
            refuse(f"vault {args[0]}")

    sys.addaudithook(guard)
    curl_cffi.Curl.perform = lambda *_args, **_kwargs: refuse("network, through curl")  # Python does not see this one
    return tried


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("record", "check", "accept"))
    parser.add_argument("--tickers", nargs="*", help="a Thai stock ends with .BK; without it, check takes every kept stock")
    parser.add_argument("--part", default="1/1")
    parser.add_argument("--folder", type=Path, default=FOLDER)
    args = parser.parse_args()
    if args.mode == "record" and not args.tickers:
        parser.error("record needs --tickers")
    load_dotenv(ROOT / ".env")

    from scripts.equity_replay import Recording, differences, outside_swapped, record, replay
    from tools.market.valuation_harness import redirect_evidence_store

    args.folder.mkdir(parents=True, exist_ok=True)
    part, parts = (int(n) for n in args.part.split("/"))
    names = sorted(args.tickers or [p.stem for p in args.folder.glob("*.bin")])[part - 1::parts]
    if args.mode == "record":
        names = [n for n in names if not (args.folder / f"{n}.bin").exists()]
    if not names:
        print("no stocks")
        return 1
    started, failed = time.monotonic(), 0

    def load(name: str) -> Recording:
        return Recording.from_bytes((args.folder / f"{name}.bin").read_bytes())

    def save(name: str, made: Recording) -> None:
        unfinished = args.folder / f"{name}.tmp"
        unfinished.write_bytes(made.to_bytes())
        unfinished.replace(args.folder / f"{name}.bin")

    with tempfile.TemporaryDirectory() as evidence, redirect_evidence_store(Path(evidence)):
        if args.mode == "record":
            with outside_swapped(now := datetime.now(timezone.utc)), ThreadPoolExecutor(3) as pool:
                markets = [(n.removesuffix(".BK"), "TH" if n.endswith(".BK") else "US") for n in names]
                for name, made in zip(names, pool.map(lambda stock: record(*stock, now), markets)):
                    if "error_code" in (made.result or {}):
                        failed += 1
                        print(f"{name}: {made.result['error_message'][:150]}")
                    save(name, made)
        else:
            tried = _close_the_outside()
            for name in names:
                kept = load(name)
                with outside_swapped(kept.at):
                    now = replay(kept)
                outside = [f"asked the outside: {what}" for what in tried]
                tried.clear()
                found = differences(kept.result, now) + outside
                if args.mode == "accept" and found and not outside and "error_code" not in now:
                    kept.result = now
                    save(name, kept)
                failed += bool(found)
                for line in found[:8]:
                    print(f"{name} {line}")
                if len(found) > 8:
                    print(f"{name} and {len(found) - 8} more")
    print(f"{args.mode}: {len(names)} stocks, {failed} {'failed' if args.mode == 'record' else 'differ'}, {time.monotonic() - started:.0f} s")
    return 1 if failed and args.mode != "accept" else 0


if __name__ == "__main__":
    raise SystemExit(main())
