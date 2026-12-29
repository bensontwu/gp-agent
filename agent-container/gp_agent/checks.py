"""Which morning checks each user has turned on. All are off until they ask."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

CALENDAR = "calendar"
EMAIL = "email"


class CheckStore:
    """The names of the checks that are on, as JSON in the user-settings table."""

    def __init__(self, table: Any) -> None:
        self._table = table  # boto3 DynamoDB Table resource

    @classmethod
    def from_env(cls) -> Optional["CheckStore"]:
        name = os.environ.get("USER_SETTINGS_TABLE")
        if not name:
            return None
        import boto3

        return cls(boto3.resource("dynamodb").Table(name))

    def get(self, user_id: str) -> set[str]:
        """Errors propagate, so that a failed read isn't taken for "off"."""
        item = self._table.get_item(Key={"user_id": user_id}, ConsistentRead=True).get("Item") or {}
        return set(json.loads(item.get("checks") or "[]"))

    def put(self, user_id: str, on: set[str]) -> None:
        self._table.update_item(
            Key={"user_id": user_id}, UpdateExpression="SET checks = :c",
            ExpressionAttributeValues={":c": json.dumps(sorted(on))})
