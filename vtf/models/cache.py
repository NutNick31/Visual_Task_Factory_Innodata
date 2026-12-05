"""Disk cache for model responses, keyed by everything that affects the reply."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class ResponseCache:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(parts: dict) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def _path(self, parts: dict) -> Path:
        k = self.key(parts)
        return self.root / k[:2] / f"{k}.json"

    def get(self, parts: dict) -> dict | None:
        p = self._path(parts)
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, parts: dict, value: dict) -> None:
        p = self._path(parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))
