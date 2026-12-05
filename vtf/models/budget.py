"""Persistent spending ledger with a hard cap.

Before each paid call the worst-case cost is reserved; if that would cross the cap the call is
refused (BudgetExceeded) and nothing is spent. After the call the reservation is replaced by the
actual cost reported by the API. The ledger survives across runs (.cache/spend.json).
"""

from __future__ import annotations

import json
import threading
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    _lock = threading.Lock()

    def __init__(self, path: Path, max_usd: float):
        self.path = Path(path)
        self.max_usd = max_usd
        self.reserved = 0.0
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {"total_usd": 0.0, "calls": 0, "by_model": {}}

    def spent(self) -> float:
        with self._lock:
            return self._load()["total_usd"]

    def reserve(self, amount: float) -> None:
        with self._lock:
            total = self._load()["total_usd"]
            if total + self.reserved + amount > self.max_usd:
                raise BudgetExceeded(
                    f"budget cap ${self.max_usd:.2f} reached (spent ${total:.4f}); raise budget.max_usd to continue")
            self.reserved += amount

    def release(self, reserved: float, actual: float, model: str | None = None) -> None:
        with self._lock:
            self.reserved = max(0.0, self.reserved - reserved)
            if actual <= 0 and model is None:
                return
            d = self._load()
            d["total_usd"] += actual
            d["calls"] += 1
            if model:
                m = d["by_model"].setdefault(model, {"usd": 0.0, "calls": 0})
                m["usd"] += actual
                m["calls"] += 1
            self.path.write_text(json.dumps(d, indent=2))
