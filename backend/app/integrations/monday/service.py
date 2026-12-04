"""Monday item creation service."""

import httpx

from app.core.config import Settings, get_settings


class MondayDispatchService:
    """Create Monday item from approved draft actions."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    async def create_item(self, title: str, body: str) -> dict[str, object]:
        """Create Monday item or return dry-run response."""
        if not self._settings.external_dispatch_enabled:
            return {"status": "dry_run", "target": "monday", "title": title, "body": body}
        if not self._settings.monday_api_token or not self._settings.monday_board_id:
            raise RuntimeError("Monday configuration missing")

        query = (
            "mutation ($boardId: ID!, $itemName: String!, $columnValues: JSON!) "
            "{ create_item(board_id: $boardId, item_name: $itemName, column_values: $columnValues) { id } }"
        )
        variables = {
            "boardId": self._settings.monday_board_id,
            "itemName": title,
            "columnValues": "{\"long_text\":\"" + body.replace("\"", "\\\"") + "\"}",
        }
        headers = {"Authorization": self._settings.monday_api_token}
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://api.monday.com/v2",
                json={"query": query, "variables": variables},
                headers=headers,
            )
            response.raise_for_status()
            return response.json()
