"""Slack draft dispatch service."""

import httpx

from app.core.config import Settings, get_settings


class SlackDispatchService:
    """Create Slack dispatch from approved draft actions."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    async def dispatch(self, title: str, body: str) -> dict[str, object]:
        """Dispatch to Slack or return dry-run response."""
        if not self._settings.external_dispatch_enabled:
            return {"status": "dry_run", "target": "slack", "title": title, "body": body}
        if not self._settings.slack_bot_token or not self._settings.slack_default_channel:
            raise RuntimeError("Slack configuration missing")

        payload = {
            "channel": self._settings.slack_default_channel,
            "text": f"*{title}*\n{body}",
        }
        headers = {"Authorization": f"Bearer {self._settings.slack_bot_token}"}
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://slack.com/api/chat.postMessage",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            return response.json()
