"""Per-call token and cost logging."""

from __future__ import annotations

import json
from dataclasses import asdict
from dataclasses import dataclass
from datetime import UTC, datetime

from app.core.config import Settings, get_settings


@dataclass(slots=True)
class CostEvent:
    """Cost event payload."""

    operation: str
    tokens_in: int
    tokens_out: int
    usd_cost: float
    timestamp: str


class CostTracker:
    """Track and persist model/token costs to JSONL."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Approximate token count for budgeting in scaffold phase."""
        return max(1, len(text.split()))

    @staticmethod
    def estimate_cost_usd(tokens_in: int, tokens_out: int) -> float:
        """Conservative estimated cost for guardrail checks."""
        return (tokens_in + tokens_out) * 0.000005

    def log_event(self, operation: str, tokens_in: int, tokens_out: int, usd_cost: float) -> CostEvent:
        """Append event to cost_log.jsonl."""
        event = CostEvent(
            operation=operation,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            usd_cost=usd_cost,
            timestamp=datetime.now(tz=UTC).isoformat(),
        )
        self._settings.cost_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._settings.cost_log_path.open("a", encoding="utf-8") as file_handle:
            file_handle.write(json.dumps(asdict(event)) + "\n")
        return event

    def total_spend(self) -> float:
        """Compute cumulative spend from JSONL file."""
        if not self._settings.cost_log_path.exists():
            return 0.0
        total = 0.0
        with self._settings.cost_log_path.open("r", encoding="utf-8") as file_handle:
            for line in file_handle:
                if line.strip():
                    payload = json.loads(line)
                    total += float(payload.get("usd_cost", 0.0))
        return total
