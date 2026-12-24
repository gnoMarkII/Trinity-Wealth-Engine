"""What each outside source last answered, so a gap in the data is seen instead of guessed."""
from core.data_health.recorder import check, reason_of, report, report_cached, set_sink, watched
from core.data_health.state import Outcome

__all__ = ["Outcome", "check", "reason_of", "report", "report_cached", "set_sink", "watched"]
