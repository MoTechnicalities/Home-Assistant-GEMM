from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EntityState:
    entity_id: str
    domain: str
    state: str
    attributes: dict[str, Any] = field(default_factory=dict)


class StateEngine:
    def __init__(self) -> None:
        self.entities: dict[str, EntityState] = {}
        self.events: list[dict[str, Any]] = []

    def upsert_entity(
        self,
        entity_id: str,
        domain: str,
        state: str,
        attributes: dict[str, Any] | None = None,
    ) -> EntityState:
        item = EntityState(
            entity_id=entity_id,
            domain=domain,
            state=state,
            attributes=dict(attributes or {}),
        )
        self.entities[entity_id] = item
        return item

    def get_entity(self, entity_id: str) -> EntityState:
        item = self.entities.get(entity_id)
        if item is None:
            raise KeyError(f"entity not found: {entity_id}")
        return item

    def list_entities(self) -> list[EntityState]:
        return list(self.entities.values())

    def apply_action(self, action: str, slots: dict[str, str] | None = None, source: str = "api") -> dict[str, Any]:
        slots = dict(slots or {})
        entity_id = slots.get("entity_id")
        if not entity_id:
            raise ValueError("slots.entity_id is required")

        entity = self.entities.get(entity_id)
        domain, op = action.split(".", 1) if "." in action else ("", action)
        if entity is None:
            raise KeyError(f"entity not found: {entity_id}")
        if domain and entity.domain != domain and domain != "sensor":
            raise ValueError(f"domain mismatch: action={domain}, entity={entity.domain}")

        if op == "turn_on":
            entity.state = "on"
        elif op == "turn_off":
            entity.state = "off"
        elif op == "lock":
            entity.state = "locked"
        elif op == "unlock":
            entity.state = "unlocked"
        elif op == "read":
            # Sensor reads are non-mutating; return current snapshot.
            pass
        else:
            raise ValueError(f"unsupported action: {action}")

        if "value" in slots:
            entity.attributes["value"] = slots["value"]

        event = {
            "source": source,
            "action": action,
            "entity_id": entity_id,
            "result_state": entity.state,
            "slots": slots,
        }
        self.events.append(event)
        return {
            "ok": True,
            "action": action,
            "entity": asdict(entity),
            "event_index": len(self.events) - 1,
        }

    def load_yaml(self, path: str | Path) -> None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        items = raw.get("entities", []) if isinstance(raw, dict) else []
        self.entities.clear()
        for item in items:
            self.upsert_entity(
                entity_id=str(item["entity_id"]),
                domain=str(item["domain"]),
                state=str(item["state"]),
                attributes=dict(item.get("attributes", {})),
            )

    def save_yaml(self, path: str | Path) -> None:
        payload = {
            "entities": [asdict(item) for item in self.list_entities()],
        }
        Path(path).write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")