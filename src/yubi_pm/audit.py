"""Append-only, hash-chained audit log. Every decision (approve/reject/cure/event) is recorded;
altering, deleting or reordering any entry breaks verification."""
from __future__ import annotations

import hashlib
import json
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple

GENESIS = "0" * 64


def _digest(entry_without_hash: Dict[str, Any]) -> str:
    blob = json.dumps(entry_without_hash, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


class AuditLog:
    def __init__(self) -> None:
        self.entries: List[Dict[str, Any]] = []
        self.head = GENESIS
        self._lock = threading.Lock()

    def append(self, kind: str, data: Dict[str, Any]) -> str:
        with self._lock:
            entry = {"seq": len(self.entries), "kind": kind, "data": data, "prev": self.head}
            entry["hash"] = _digest(entry)
            self.entries.append(entry)
            self.head = entry["hash"]
            return entry["hash"]

    @staticmethod
    def verify(entries: Iterable[Dict[str, Any]]) -> Tuple[bool, Optional[int]]:
        prev = GENESIS
        for i, e in enumerate(entries):
            body = {k: e[k] for k in ("seq", "kind", "data", "prev")}
            if e.get("seq") != i or e.get("prev") != prev or _digest(body) != e.get("hash"):
                return False, i
            prev = e["hash"]
        return True, None

    def dump_jsonl(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for e in self.entries:
                fh.write(json.dumps(e, sort_keys=True) + "\n")

    @staticmethod
    def load_jsonl(path: str) -> List[Dict[str, Any]]:
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]