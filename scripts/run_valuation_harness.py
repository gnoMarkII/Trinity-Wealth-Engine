"""Valuation sanity harness: run the equity valuation over a fixed universe and flag outputs that
disagree with the company's cash flows, the solver bounds, the consensus or the other DCF engine.

Modes (no LLM calls, no sidecar or vault note writes):

  live     Run the quant pipeline per ticker (network), capture the exact DCF inputs, evaluate.
           .venv\\Scripts\\python scripts/run_valuation_harness.py live
           .venv\\Scripts\\python scripts/run_valuation_harness.py live --tickers ROP FTNT
  replay   Re-run both DCF engines offline from captured inputs (a run folder or a fixture folder),
           to see the effect of a dcf_valuation.py change on identical inputs.
           .venv\\Scripts\\python scripts/run_valuation_harness.py replay data/valuation_harness/runs/<run>
  compare  Diff two run folders ticker by ticker.
           .venv\\Scripts\\python scripts/run_valuation_harness.py compare <run_a> <run_b>

Each run writes summary.json and report.md under data/valuation_harness/runs/<timestamp>_<mode>/.
Do not run `live` while the full pytest suite is running (the vault write guard is shared).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

from core.equity_analytics.valuation_sanity import ROOT_CAUSE_LABELS_TH, evaluate_valuation  # noqa: E402
from tools.market.valuation_harness import build_snapshot, replay_capture, run_live  # noqa: E402

HARNESS_DIR = PROJECT_ROOT / "data" / "valuation_harness"
UNIVERSE_FILE = PROJECT_ROOT / "tests" / "fixtures" / "valuation_harness" / "universe.json"


def _num(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, Decimal) else value


def _new_run_dir(mode: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = HARNESS_DIR / "runs" / f"{stamp}_{mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _load_universe() -> Dict[str, str]:
    data = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8"))
    return {t: group for group, tickers in data["groups"].items() for t in tickers}


def _entry(ticker: str, group: str, quant: Dict[str, Any], record: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    snap = build_snapshot(ticker, quant, record)
    report = evaluate_valuation(snap)
    return {
        "ticker": snap.ticker,
        "group": group,
        "archetype": snap.archetype,
        "price": _num(snap.price),
        "intrinsic_today": _num(snap.intrinsic_today),
        "target_12m": _num(snap.target_12m),
        "upside_12m_pct": _num(snap.upside_12m_pct),
        "implied_growth_pct": _num(snap.implied_growth_pct),
        "generic_base_target": _num(snap.generic_base_target),
        "consensus_target": _num(snap.consensus_target),
        "reverse_status": snap.reverse_status,
        "stance": ((quant.get("deterministic_scorecard") or {}).get("action_stance")),
        "findings": [
            {"check_id": f.check_id, "severity": f.severity, "root_cause": f.root_cause,
             "value": _num(f.value), "threshold": f.threshold, "message": f.message}
            for f in report.findings
        ],
        "root_causes": list(report.root_causes),
    }


def _fmt(value: Any, suffix: str = "") -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:,.2f}{suffix}"
    return f"{value}{suffix}"


def _write_outputs(run_dir: Path, mode: str, entries: List[Dict[str, Any]], errors: Dict[str, str]) -> None:
    summary = {"mode": mode, "generated_at": datetime.now(timezone.utc).isoformat(), "entries": entries, "errors": errors}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    counts: Dict[str, List[str]] = {}
    for e in entries:
        for rc in e["root_causes"]:
            counts.setdefault(rc, []).append(e["ticker"])
    lines = [
        f"# Valuation Harness Report ({mode})",
        "",
        f"สร้างเมื่อ {summary['generated_at']} | หุ้น {len(entries)} ตัว | ผิดพลาด {len(errors)} ตัว",
        "",
        "## สรุปตามรากปัญหา",
        "",
        "| ราก | จำนวน | หุ้น |",
        "|---|---|---|",
    ]
    for rc, tickers in sorted(counts.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"| {ROOT_CAUSE_LABELS_TH.get(rc, rc)} | {len(tickers)} | {', '.join(tickers)} |")
    clean = [e["ticker"] for e in entries if not e["findings"]]
    lines += ["", f"ไม่พบปัญหา: {', '.join(clean) if clean else '–'}", "", "## รายตัว", "",
              "| หุ้น | กลุ่ม | archetype | ราคา | มูลค่าวันนี้ | เป้า 12M | Upside | Implied g | Generic | Consensus | Stance | กฎที่ไม่ผ่าน |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in entries:
        ids = ", ".join(f["check_id"] for f in e["findings"]) or "–"
        lines.append(
            f"| {e['ticker']} | {e['group']} | {e['archetype'] or '–'} | {_fmt(e['price'])} | {_fmt(e['intrinsic_today'])} | "
            f"{_fmt(e['target_12m'])} | {_fmt(e['upside_12m_pct'], '%')} | {_fmt(e['implied_growth_pct'], '%')} | "
            f"{_fmt(e['generic_base_target'])} | {_fmt(e['consensus_target'])} | {e['stance'] or '–'} | {ids} |"
        )
    lines += ["", "## รายละเอียด", ""]
    for e in entries:
        if not e["findings"]:
            continue
        lines.append(f"### {e['ticker']}")
        for f in e["findings"]:
            lines.append(f"- **{f['check_id']}** ({f['severity']}, {ROOT_CAUSE_LABELS_TH.get(f['root_cause'])}): "
                         f"{f['message']} [เกณฑ์ {f['threshold']}]")
        lines.append("")
    if errors:
        lines += ["## ผิดพลาด", ""] + [f"- {t}: {msg}" for t, msg in errors.items()]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[HARNESS {mode.upper()}] | {len(entries)} ok, {len(errors)} errors | {run_dir}")


def cmd_live(tickers: Optional[List[str]], delay: float) -> Path:
    universe = _load_universe()
    selected = {t.upper(): universe.get(t.upper(), "adhoc") for t in tickers} if tickers else universe
    run_dir = _new_run_dir("live")
    captures = run_dir / "captures"
    captures.mkdir()
    cas_dir = HARNESS_DIR / "cas"
    cas_dir.mkdir(parents=True, exist_ok=True)
    entries, errors = [], {}
    for i, (ticker, group) in enumerate(selected.items(), 1):
        started = time.monotonic()
        try:
            quant, record = run_live(ticker, cas_dir)
            record["group"] = group
            (captures / f"{ticker}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            entries.append(_entry(ticker, group, quant, record))
            print(f"[HARNESS LIVE {ticker}] | {i}/{len(selected)} | {time.monotonic() - started:.0f}s")
        except Exception as exc:  # one bad ticker must not stop the run
            errors[ticker] = f"{type(exc).__name__}: {exc}"
            print(f"[HARNESS LIVE {ticker}] | failed | {errors[ticker]}")
        if delay and i < len(selected):
            time.sleep(delay)
    _write_outputs(run_dir, "live", entries, errors)
    return run_dir


def cmd_replay(source: Path) -> Path:
    capture_dir = source / "captures" if (source / "captures").is_dir() else source
    run_dir = _new_run_dir("replay")
    entries, errors = [], {}
    for path in sorted(capture_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        ticker = record.get("ticker") or path.stem
        try:
            entries.append(_entry(ticker, record.get("group", "adhoc"), replay_capture(record), record))
        except Exception as exc:
            errors[ticker] = f"{type(exc).__name__}: {exc}"
    _write_outputs(run_dir, f"replay of {source.name}", entries, errors)
    return run_dir


def cmd_compare(run_a: Path, run_b: Path) -> None:
    a = {e["ticker"]: e for e in json.loads((run_a / "summary.json").read_text(encoding="utf-8"))["entries"]}
    b = {e["ticker"]: e for e in json.loads((run_b / "summary.json").read_text(encoding="utf-8"))["entries"]}
    lines = [f"# Compare {run_a.name} -> {run_b.name}", "",
             "| หุ้น | มูลค่าวันนี้ | เป้า 12M | Upside | Implied g | กฎที่ไม่ผ่าน |", "|---|---|---|---|---|---|"]
    for t in sorted(set(a) | set(b)):
        x, y = a.get(t, {}), b.get(t, {})
        fa = ",".join(f["check_id"] for f in x.get("findings", [])) or "–"
        fb = ",".join(f["check_id"] for f in y.get("findings", [])) or "–"
        lines.append(
            f"| {t} | {_fmt(x.get('intrinsic_today'))} → {_fmt(y.get('intrinsic_today'))} | "
            f"{_fmt(x.get('target_12m'))} → {_fmt(y.get('target_12m'))} | "
            f"{_fmt(x.get('upside_12m_pct'), '%')} → {_fmt(y.get('upside_12m_pct'), '%')} | "
            f"{_fmt(x.get('implied_growth_pct'), '%')} → {_fmt(y.get('implied_growth_pct'), '%')} | {fa} → {fb} |"
        )
    out = run_b / f"compare_vs_{run_a.name}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"[HARNESS COMPARE] | {len(set(a) | set(b))} tickers | {out}")


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Thai report lines on a cp1252 Windows console
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    live = sub.add_parser("live")
    live.add_argument("--tickers", nargs="*")
    live.add_argument("--delay", type=float, default=2.0, help="seconds between tickers (provider courtesy)")
    replay = sub.add_parser("replay")
    replay.add_argument("source", type=Path)
    compare = sub.add_parser("compare")
    compare.add_argument("run_a", type=Path)
    compare.add_argument("run_b", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "live":
        cmd_live(args.tickers, args.delay)
    elif args.mode == "replay":
        cmd_replay(args.source)
    else:
        cmd_compare(args.run_a, args.run_b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
