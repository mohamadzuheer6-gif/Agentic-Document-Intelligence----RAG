"""Hard budget guardrail service."""

from app.core.config import Settings, get_settings
from app.observability.cost_tracker import CostTracker


class BudgetExceededError(RuntimeError):
    """Raised when operation would exceed hard budget."""


class BudgetGuard:
    """Check and enforce hard USD budget."""

    def __init__(self, tracker: CostTracker, settings: Settings | None = None) -> None:
        self._tracker = tracker
        self._settings = settings or get_settings()

    def ensure_within_budget(self, projected_increment_usd: float) -> None:
        """Fail gracefully if projected spend exceeds budget."""
        current = self._tracker.total_spend()
        if current + projected_increment_usd > self._settings.hard_budget_usd:
            raise BudgetExceededError(
                "Budget exceeded: operation blocked to keep total spend within hard limit."
            )
