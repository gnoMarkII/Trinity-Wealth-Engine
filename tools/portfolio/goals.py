import csv
import json
import math
import os
import tempfile
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal, Optional, List, Dict

import frontmatter
from filelock import FileLock, Timeout
from langchain_core.tools import tool

from core.investor_essence.funding import evaluate_goal_tension
from core.logger import get_logger
from tools._atomic_io import _atomic_write_to

from tools.archivist.metadata import dump_note
from tools.archivist.maintenance_guard import assert_write_allowed
from tools.portfolio.adapters.markdown.identity import portfolio_note_identity
from tools.portfolio.adapters.markdown.paths import get_vault_path
from tools.tool_errors import LOCK_TIMEOUT, validation_error
from .core import _load_or_init, _recalc_all, _get_portfolio_lock
from tools.portfolio.domain.calculations import passive_income_ytd_as_of
from .models import _now_iso, GoalItem, GoalsState, PortfolioState
from tools.portfolio.domain.models import MONEY_QUANTUM, quantize_decimal, to_decimal
from .constants import (
    CASH_THB_SYMBOL,
    CASH_USD_SYMBOL,
    _MONEY_DP,
    _PCT_DP,
    _LOCK_TIMEOUT,
    VAULT_PATH,
    GOALS_PATH,
)

log = get_logger(__name__)

_GOALS_KEY_ORDER = ("schema_version", "doc_type", "last_updated", "goals")
GOALS_ITEMS_DIR = VAULT_PATH / "20_Portfolio_Management/Goals/Items"
_GOALS_LOCK_PATH = str(GOALS_PATH) + ".lock"
_goals_lock = FileLock(_GOALS_LOCK_PATH, timeout=_LOCK_TIMEOUT)


def _get_goals_filepath() -> Path:
    return GOALS_PATH


def _atomic_write_goals(serialized: str) -> None:
    _atomic_write_to(GOALS_PATH, serialized)


def _goal_item_to_md(goal: GoalItem) -> str:
    item_key = f"{goal.name}:{goal.goal_type}:{goal.created_date}"
    note_id, document_key = portfolio_note_identity(
        get_vault_path(), goal.portfolio_id, "goal_item", item_key
    )
    metadata = {
        "schema_version": 2,
        "note_id": note_id,
        "document_key": document_key,
        "title": goal.name,
        "entity_type": "goal",
        "document_role": "portfolio_item",
        "portfolio_id": goal.portfolio_id,
        "search_scope": "excluded",
        "derived": True,
        "name": goal.name,
        "goal_type": goal.goal_type,
        "target_amount_thb": goal.target_amount_thb,
        "created_date": goal.created_date,
    }
    if goal.deadline is not None:
        metadata["deadline"] = goal.deadline
    if goal.notes is not None:
        metadata["notes"] = goal.notes
    if goal.bucket_id is not None:
        metadata["bucket_id"] = goal.bucket_id
    if getattr(goal, "priority_tier", None) is not None:
        metadata["priority_tier"] = goal.priority_tier
    if getattr(goal, "flexibility", None) is not None:
        metadata["flexibility"] = goal.flexibility
    if getattr(goal, "monthly_savings_thb", 0.0):
        metadata["monthly_savings_thb"] = goal.monthly_savings_thb
    return dump_note(metadata, "")



def _sync_goals_sidecars(state: GoalsState) -> None:
    assert_write_allowed(GOALS_ITEMS_DIR)
    GOALS_ITEMS_DIR.mkdir(parents=True, exist_ok=True)
    live: set[str] = set()

    for goal in state.goals:
        safe = goal.name.replace("/", "_").replace(" ", "_")
        _atomic_write_to(GOALS_ITEMS_DIR / f"{safe}.md", _goal_item_to_md(goal))
        live.add(safe)

    for old in GOALS_ITEMS_DIR.glob("*.md"):
        if old.stem not in live:
            old.unlink(missing_ok=True)
            log.debug("[SIDECAR DEL] | goals/%s", old.name)


def _save_goals(post: frontmatter.Post, state: GoalsState) -> None:
    state.last_updated = _now_iso()
    dump = state.model_dump(exclude_none=True)

    ordered: dict = {}
    for key in _GOALS_KEY_ORDER:
        if key in dump:
            ordered[key] = dump.pop(key)
    ordered.update(dump)

    post.metadata.clear()
    post.metadata.update(ordered)
    note_id, document_key = portfolio_note_identity(get_vault_path(), "default", "goals")
    post.metadata.update(
        {
            "schema_version": 2,
            "note_id": note_id,
            "document_key": document_key,
            "title": "Portfolio Goals",
            "entity_type": "portfolio_state",
            "document_role": "goals",
            "portfolio_id": "default",
            "search_scope": "excluded",
        }
    )
    post.content = ""

    _atomic_write_goals(frontmatter.dumps(post, sort_keys=False))
    _sync_goals_sidecars(state)


def _load_or_init_goals() -> tuple[frontmatter.Post, GoalsState]:
    if not GOALS_PATH.exists():
        assert_write_allowed(GOALS_PATH)
        GOALS_PATH.parent.mkdir(parents=True, exist_ok=True)
        post = frontmatter.Post(content="")
        state = GoalsState(last_updated=_now_iso())
        _save_goals(post, state)
        return post, state

    with GOALS_PATH.open("r", encoding="utf-8") as f:
        post = frontmatter.load(f)

    if not post.metadata:
        log.warning("Goals.md ไม่มี YAML frontmatter — บูตข้อมูลใหม่")
        state = GoalsState(last_updated=_now_iso())
        _save_goals(post, state)
        return post, state

    state = GoalsState.model_validate(post.metadata)
    return post, state


@tool
def set_goal(
    name: str,
    goal_type: Literal["nav_target", "cash_target", "passive_income_ytd", "bucket_target"],
    target_amount_thb: float,
    deadline: str | None = None,
    years_from_now: int | None = None,
    notes: str | None = None,
    portfolio_id: str = "default",
    bucket_id: str | None = None,
    priority_tier: Literal["needs", "wants", "wishes"] = "wants",
    flexibility: Literal["none", "timeline_flexible", "amount_flexible", "fully_flexible"] = "none",
    monthly_savings_thb: float = 0.0,
) -> str:
    """บันทึกหรืออัปเดตเป้าหมายทางการเงิน (Financial Goals).

    Args:
        name (str): ชื่อเป้าหมายทางการเงิน (ไม่ซ้ำกัน).
        goal_type (str): ประเภทเป้าหมาย ('nav_target', 'cash_target', 'passive_income_ytd', 'bucket_target').
        target_amount_thb (float): มูลค่าเป้าหมายในหน่วยบาท (> 0).
        deadline (str | None): วันครบกำหนดรูปแบบ 'YYYY-MM-DD'.
        years_from_now (int | None): จำนวนปีข้างหน้า (ใช้แทน deadline).
        notes (str | None): หมายเหตุเพิ่มเติม.
        portfolio_id (str): รหัสพอร์ตการลงทุน (ค่าเริ่มต้น 'default').
        bucket_id (str | None): รหัส Strategy Bucket ที่ผูกกับเป้าหมาย.
        priority_tier (str): ระดับความสำคัญ ('needs', 'wants', 'wishes').
        flexibility (str): ความยืดหยุ่นของเป้าหมาย.
        monthly_savings_thb (float): เงินออมรายเดือนต่อเป้าหมาย (บาท).

    Returns:
        str: สถานะการบันทึกหรือข้อความ 'Error: ...' หากข้อมูลไม่ถูกต้อง.
    """
    try:
        nm = name.strip()
        if not nm:
            return validation_error("name ต้องไม่ว่าง")
        if target_amount_thb <= 0:
            return validation_error("target_amount_thb ต้องมากกว่า 0")
        if years_from_now is not None:
            if years_from_now <= 0:
                return validation_error("years_from_now ต้องมากกว่า 0")
            if deadline is not None:
                return validation_error("ห้ามระบุทั้ง deadline และ years_from_now พร้อมกัน")
            target_year = datetime.now().year + years_from_now
            deadline = f"{target_year}-12-31"

        if deadline is not None:
            try:
                datetime.strptime(deadline, "%Y-%m-%d")
            except ValueError:
                return validation_error(f"deadline ต้องอยู่ในรูปแบบ 'YYYY-MM-DD' (got '{deadline}')")

        try:
            with _goals_lock:
                post, state = _load_or_init_goals()
                today = datetime.now().strftime("%Y-%m-%d")

                existing_idx = next(
                    (i for i, g in enumerate(state.goals) if g.name == nm), None
                )
                preserved_date = (
                    state.goals[existing_idx].created_date if existing_idx is not None else today
                )
                new_goal = GoalItem(
                    name=nm,
                    goal_type=goal_type,
                    target_amount_thb=target_amount_thb,
                    deadline=deadline,
                    notes=notes,
                    created_date=preserved_date,
                    portfolio_id=portfolio_id,
                    bucket_id=bucket_id,
                    priority_tier=priority_tier,
                    flexibility=flexibility,
                    monthly_savings_thb=monthly_savings_thb,
                )
                if existing_idx is not None:
                    state.goals[existing_idx] = new_goal
                    action = "[GOAL UPD]"
                else:
                    state.goals.append(new_goal)
                    action = "[GOAL SET]"
                _save_goals(post, state)
                total = len(state.goals)
        except Timeout:
            return LOCK_TIMEOUT.format(detail=f"goals lock {_LOCK_TIMEOUT}s")
        except ValueError as e:
            return f"Error: {e}"

        dl_note = f" | deadline: {deadline}" if deadline else ""
        return f"{action} {nm} ({goal_type}) target: {target_amount_thb:,.2f} THB{dl_note} | total: {total}"
    except Exception as exc:
        return f"Error: {exc}"



@tool
def remove_goal(name: str) -> str:
    """ลบเป้าหมายทางการเงินออกจากระบบ.

    Args:
        name (str): ชื่อเป้าหมายที่ต้องการลบ.

    Returns:
        str: สถานะการลบและจำนวนเป้าหมายที่เหลือ หรือข้อความ 'Error: ...'.
    """
    try:
        nm = name.strip()
        if not nm:
            return validation_error("name ต้องไม่ว่าง")

        try:
            with _goals_lock:
                post, state = _load_or_init_goals()
                existing = next((g for g in state.goals if g.name == nm), None)
                if existing is None:
                    return validation_error(f"ไม่พบเป้าหมาย '{nm}'")
                state.goals.remove(existing)
                _save_goals(post, state)
                remaining = len(state.goals)
        except Timeout:
            return LOCK_TIMEOUT.format(detail=f"goals lock {_LOCK_TIMEOUT}s")
        except ValueError as e:
            return f"Error: {e}"

        return f"[GOAL DEL] {nm} | remaining: {remaining}"
    except Exception as exc:
        return f"Error: {exc}"


def _compute_structured_goals(
    goals_state: GoalsState,
    portfolio_id: str | None = None,
) -> list[dict]:
    now = datetime.now()
    results = []
    port_states: dict[str, PortfolioState] = {}

    for g in goals_state.goals:
        pid = g.portfolio_id if g.portfolio_id else "default"
        if portfolio_id and pid != portfolio_id:
            continue

        if pid not in port_states:
            try:
                p_lock = _get_portfolio_lock(pid)
                with p_lock:
                    _, p_state = _load_or_init(portfolio_id=pid)
                    _recalc_all(p_state)
                    port_states[pid] = p_state
            except Timeout:
                # Never silently return 0 THB on transient lock contention; propagate so
                # callers surface 503/retry and preserve last known goal progress in UI.
                raise
            except Exception as exc:
                log.warning("Failed to load portfolio state for goal progress (portfolio_id=%s): %s", pid, exc)
                p_state = PortfolioState(last_updated=_now_iso())
                port_states[pid] = p_state
        else:
            p_state = port_states[pid]

        # Decimal math (B2 / §5.3); the goal entry dict is a read model, so it gets floats.
        current_fx = to_decimal(p_state.fx_rates.get("USDTHB", 0.0) or 0.0)
        cash_thb = to_decimal(next(
            (h.units for h in p_state.holdings if h.symbol == CASH_THB_SYMBOL), 0
        ))
        cash_usd = to_decimal(next(
            (h.units for h in p_state.holdings if h.symbol == CASH_USD_SYMBOL), 0
        ))
        total_cash_thb = cash_thb + cash_usd * current_fx
        nav = to_decimal(p_state.summary.total_value_thb)
        passive_ytd = to_decimal(passive_income_ytd_as_of(p_state.summary, _now_iso()))

        if g.goal_type == "nav_target":
            current_d = nav
        elif g.goal_type == "cash_target":
            current_d = total_cash_thb
        elif g.goal_type == "bucket_target":
            current_d = (
                sum((to_decimal(h.market_value_thb) for h in p_state.holdings if h.bucket_id == g.bucket_id), Decimal("0"))
                if g.bucket_id
                else Decimal("0")
            )
        else:
            current_d = passive_ytd

        target_d = to_decimal(g.target_amount_thb)
        current = float(quantize_decimal(current_d, MONEY_QUANTUM))
        pct = (
            float(quantize_decimal(current_d / target_d * 100, Decimal(1).scaleb(-_PCT_DP)))
            if target_d > 0
            else 0.0
        )

        priority_tier = getattr(g, "priority_tier", "wants") or "wants"
        flexibility = getattr(g, "flexibility", "none") or "none"
        monthly_savings = getattr(g, "monthly_savings_thb", 0.0) or 0.0

        entry: dict = {
            "name": g.name,
            "goal_type": g.goal_type,
            "target_amount_thb": g.target_amount_thb,
            "current_amount_thb": round(current, _MONEY_DP),
            "progress_pct": pct,
            "portfolio_id": pid,
            "bucket_id": g.bucket_id,
            "priority_tier": priority_tier,
            "flexibility": flexibility,
            "monthly_savings_thb": monthly_savings,
        }
        days_left = None
        if g.deadline:
            try:
                dl = datetime.strptime(g.deadline, "%Y-%m-%d")
                entry["deadline"] = g.deadline
                days_left = (dl - now).days
                entry["deadline_days_left"] = days_left
            except ValueError:
                entry["deadline"] = g.deadline
        if g.notes:
            entry["notes"] = g.notes

        # Tension & Required Return Analysis
        months_remaining = max(1, math.ceil(days_left / 30.4375)) if days_left is not None and days_left > 0 else None
        tension_report = evaluate_goal_tension(
            current_amount=Decimal(str(round(current, _MONEY_DP))),
            target_amount=Decimal(str(g.target_amount_thb)),
            monthly_savings=Decimal(str(monthly_savings)),
            months_remaining=months_remaining,
            priority_tier=priority_tier,
        )
        entry["required_return_pct"] = (
            float(tension_report.required_return_cagr_pct)
            if tension_report.required_return_cagr_pct is not None
            else None
        )
        entry["tension_level"] = tension_report.tension_level.value
        entry["adjustment_levers"] = tension_report.levers.to_dict()

        results.append(entry)
    return results


def get_structured_goals(
    portfolio_id: Optional[str] = None,
) -> List[Dict]:
    with _goals_lock:
        _, goals_state = _load_or_init_goals()
    return _compute_structured_goals(goals_state=goals_state, portfolio_id=portfolio_id)


@tool
def get_goals_progress(portfolio_id: str | None = None) -> str:
    """เรียกดูความคืบหน้าของเป้าหมายทั้งหมด.

    Args:
        portfolio_id (str | None): รหัสพอร์ตที่ต้องการกรอง (None เพื่อดึงทั้งหมด).

    Returns:
        str: JSON สรุปจำนวนและความคืบหน้าของเป้าหมายทางการเงิน.
    """
    try:
        try:
            results = get_structured_goals(portfolio_id=portfolio_id)
        except Timeout:
            return json.dumps(
                {"error": f"lock timeout ({_LOCK_TIMEOUT}s) — มี operation อื่นทำงาน"},
                ensure_ascii=False,
            )

        return json.dumps(
            {
                "n_goals": len(results),
                "goals": results,
                "generated_at": _now_iso(),
            },
            ensure_ascii=False,
            indent=2,
        )
    except Exception as exc:
        return f"Error: {exc}"


def structured_upsert_goal(
    name: str,
    goal_type: Literal["nav_target", "cash_target", "passive_income_ytd", "bucket_target"],
    target_amount_thb: float,
    deadline: str | None = None,
    years_from_now: int | None = None,
    notes: str | None = None,
    portfolio_id: str = "default",
    bucket_id: str | None = None,
    new_name: str | None = None,
    priority_tier: Literal["needs", "wants", "wishes"] = "wants",
    flexibility: Literal["none", "timeline_flexible", "amount_flexible", "fully_flexible"] = "none",
    monthly_savings_thb: float = 0.0,
) -> list[dict]:
    nm = name.strip()
    if not nm:
        raise ValueError("name ต้องไม่ว่าง")
    if target_amount_thb <= 0:
        raise ValueError("target_amount_thb ต้องมากกว่า 0")
    if years_from_now is not None:
        if years_from_now <= 0:
            raise ValueError("years_from_now ต้องมากกว่า 0")
        if deadline is not None:
            raise ValueError("ห้ามระบุทั้ง deadline และ years_from_now พร้อมกัน")
        target_year = datetime.now().year + years_from_now
        deadline = f"{target_year}-12-31"
    if deadline is not None:
        try:
            datetime.strptime(deadline, "%Y-%m-%d")
        except ValueError:
            raise ValueError(f"deadline ต้องอยู่ในรูปแบบ 'YYYY-MM-DD' (got '{deadline}')")

    with _goals_lock:
        post, state = _load_or_init_goals()
        today = datetime.now().strftime("%Y-%m-%d")
        existing_idx = next(
            (i for i, g in enumerate(state.goals) if g.name == nm and g.portfolio_id == portfolio_id), None
        )
        if existing_idx is None:
            existing_idx = next(
                (i for i, g in enumerate(state.goals) if g.name == nm), None
            )
        if existing_idx is not None:
            final_name = new_name.strip() if new_name and new_name.strip() and new_name.strip() != nm else nm
            duplicate = next(
                (g for i, g in enumerate(state.goals) if g.name == final_name and g.portfolio_id == portfolio_id and i != existing_idx),
                None,
            )
            if duplicate:
                raise ValueError(f"เป้าหมายชื่อ '{final_name}' มีอยู่แล้วในพอร์ตนี้")
            preserved_date = state.goals[existing_idx].created_date
        else:
            final_name = new_name.strip() if new_name and new_name.strip() else nm
            duplicate = next(
                (g for g in state.goals if g.name == final_name and g.portfolio_id == portfolio_id),
                None,
            )
            if duplicate:
                raise ValueError(f"เป้าหมายชื่อ '{final_name}' มีอยู่แล้วในพอร์ตนี้")
            preserved_date = today

        new_goal = GoalItem(
            name=final_name,
            goal_type=goal_type,
            target_amount_thb=target_amount_thb,
            deadline=deadline,
            notes=notes,
            created_date=preserved_date,
            portfolio_id=portfolio_id,
            bucket_id=bucket_id,
            priority_tier=priority_tier,
            flexibility=flexibility,
            monthly_savings_thb=monthly_savings_thb,
        )
        if existing_idx is not None:
            state.goals[existing_idx] = new_goal
        else:
            state.goals.append(new_goal)
        _save_goals(post, state)

    return get_structured_goals(portfolio_id=None)



def structured_remove_goal(name: str, portfolio_id: str | None = None) -> list[dict]:
    nm = name.strip()
    if not nm:
        raise ValueError("name ต้องไม่ว่าง")
    with _goals_lock:
        post, state = _load_or_init_goals()
        existing = next((g for g in state.goals if g.name == nm and (portfolio_id is None or g.portfolio_id == portfolio_id)), None)
        if existing is None:
            raise ValueError(f"ไม่พบเป้าหมาย '{nm}'")
        state.goals.remove(existing)
        _save_goals(post, state)
    return get_structured_goals(portfolio_id=None)
