"""PortfolioGoalService — Goal CRUD (set, remove, read progress)."""
import json
from typing import Optional, List, Dict, Literal

from core.investor_essence.funding import simulate_goal_plan
from core.investor_essence.models import GoalPlanSimulation
from tools.portfolio.domain.models import GoalsState, GoalItem, _now_iso
from tools.portfolio.ports.goals_port import GoalsRepositoryPort
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort


class PortfolioGoalService:
    """Handles all Goal set/remove/read operations."""

    def __init__(self, goals_repo: GoalsRepositoryPort, repo: Optional[PortfolioRepositoryPort] = None) -> None:
        self.goals_repo = goals_repo
        self.repo = repo

    def _check_goal_bucket(self, bucket_id: Optional[str], portfolio_id: str) -> None:
        if not bucket_id:
            raise ValueError("เป้าหมายแบบ Bucket ต้องเลือก Bucket ที่จะติดตาม")
        if self.repo is None:
            return
        targets = self.repo.load_state(portfolio_id).allocation_targets
        if all(t.bucket_id != bucket_id for t in targets):
            known = ", ".join(f"{t.bucket_id} ({t.name})" for t in targets)
            raise ValueError(f"ไม่พบ Bucket '{bucket_id}' ในพอร์ตนี้ ที่มีคือ: {known}")

    def set_goal(
        self,
        name: str,
        goal_type: Literal["nav_target", "cash_target", "passive_income_ytd", "bucket_target"],
        target_amount_thb: float,
        deadline: Optional[str] = None,
        years_from_now: Optional[int] = None,
        notes: Optional[str] = None,
        portfolio_id: str = "default",
        bucket_id: Optional[str] = None,
    ) -> str:
        try:
            self.structured_upsert_goal(
                name=name,
                goal_type=goal_type,
                target_amount_thb=target_amount_thb,
                deadline=deadline,
                years_from_now=years_from_now,
                notes=notes,
                portfolio_id=portfolio_id,
                bucket_id=bucket_id,
            )
            return f"[GOAL] บันทึกเป้าหมาย '{name}' {target_amount_thb:,.2f} THB สำเร็จ"
        except Exception as e:
            return f"Error: {e}"

    def remove_goal(self, name: str) -> str:
        try:
            self.structured_remove_goal(name=name)
            return f"[GOAL] ลบเป้าหมาย '{name}' สำเร็จ"
        except Exception as e:
            return f"Error: {e}"

    def get_goals_progress(self, portfolio_id: str = "default") -> str:
        goals = self.get_structured_goals(portfolio_id=portfolio_id)
        return json.dumps(goals, ensure_ascii=False, indent=2)

    def get_structured_goals(self, portfolio_id: Optional[str] = None) -> List[Dict]:
        from tools.portfolio.goals import _compute_structured_goals
        state = self.goals_repo.load_goals(portfolio_id=portfolio_id)
        return _compute_structured_goals(goals_state=state, portfolio_id=portfolio_id)

    @staticmethod
    def simulate_goal(**plan) -> GoalPlanSimulation:
        """Try out a plan; reads and stores nothing."""
        return simulate_goal_plan(**plan)

    def structured_upsert_goal(
        self,
        name: str,
        goal_type: Literal["nav_target", "cash_target", "passive_income_ytd", "bucket_target"],
        target_amount_thb: float,
        deadline: Optional[str] = None,
        years_from_now: Optional[int] = None,
        notes: Optional[str] = None,
        portfolio_id: str = "default",
        bucket_id: Optional[str] = None,
        new_name: Optional[str] = None,
        priority_tier: Literal["needs", "wants", "wishes"] = "wants",
        flexibility: Literal["none", "timeline_flexible", "amount_flexible", "fully_flexible"] = "none",
        monthly_savings_thb: float = 0.0,
    ) -> List[Dict]:
        if target_amount_thb <= 0:
            raise ValueError("target_amount_thb ต้องมากกว่า 0")
        if goal_type == "bucket_target":
            self._check_goal_bucket(bucket_id, portfolio_id)

        if years_from_now is not None:
            if years_from_now <= 0:
                raise ValueError("years_from_now ต้องมากกว่า 0")
            if deadline is not None:
                raise ValueError("ห้ามระบุทั้ง deadline และ years_from_now พร้อมกัน")
            from datetime import datetime
            target_year = datetime.now().year + years_from_now
            deadline = f"{target_year}-12-31"

        if deadline is not None:
            from datetime import datetime
            try:
                datetime.strptime(deadline, "%Y-%m-%d")
            except ValueError:
                raise ValueError(f"deadline ต้องอยู่ในรูปแบบ 'YYYY-MM-DD' (got '{deadline}')")

        state = self.goals_repo.load_goals(portfolio_id=None)
        clean_name = name.strip()
        existing = next(
            (g for g in state.goals if g.name == clean_name and g.portfolio_id == portfolio_id), None
        )
        if existing is None:
            existing = next((g for g in state.goals if g.name == clean_name), None)

        if existing:
            final_name = new_name.strip() if new_name and new_name.strip() and new_name.strip() != clean_name else clean_name
            duplicate = next(
                (g for g in state.goals if g.name == final_name and g.portfolio_id == portfolio_id and g is not existing),
                None,
            )
            if duplicate:
                raise ValueError(f"เป้าหมายชื่อ '{final_name}' มีอยู่แล้วในพอร์ตนี้")
            existing.name = final_name
            existing.portfolio_id = portfolio_id
            existing.goal_type = goal_type
            existing.target_amount_thb = target_amount_thb
            existing.deadline = deadline
            existing.years_from_now = years_from_now
            existing.notes = notes
            existing.bucket_id = bucket_id
            existing.priority_tier = priority_tier
            existing.flexibility = flexibility
            existing.monthly_savings_thb = monthly_savings_thb
        else:
            final_name = new_name.strip() if new_name and new_name.strip() else clean_name
            duplicate = next(
                (g for g in state.goals if g.name == final_name and g.portfolio_id == portfolio_id),
                None,
            )
            if duplicate:
                raise ValueError(f"เป้าหมายชื่อ '{final_name}' มีอยู่แล้วในพอร์ตนี้")
            state.goals.append(
                GoalItem(
                    name=final_name,
                    goal_type=goal_type,
                    target_amount_thb=target_amount_thb,
                    deadline=deadline,
                    years_from_now=years_from_now,
                    notes=notes,
                    created_date=_now_iso()[:10],
                    portfolio_id=portfolio_id,
                    bucket_id=bucket_id,
                    priority_tier=priority_tier,
                    flexibility=flexibility,
                    monthly_savings_thb=monthly_savings_thb,
                )
            )
        self.goals_repo.save_goals(state)
        return self.get_structured_goals(portfolio_id=None)


    def structured_remove_goal(self, name: str, portfolio_id: Optional[str] = None) -> List[Dict]:
        clean_name = name.strip()
        state = self.goals_repo.load_goals(portfolio_id=None)
        state.goals = [
            g
            for g in state.goals
            if not (g.name == clean_name and (portfolio_id is None or g.portfolio_id == portfolio_id))
        ]
        self.goals_repo.save_goals(state)
        return self.get_structured_goals(portfolio_id=None)
