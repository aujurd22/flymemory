"""Append-only quarantine/candidate store for FlyMemory 2.0.

Low-confidence or unverified writes go here instead of the main library. Each
line is an event in JSONL; listing replays events and returns the latest state.
No secret is stored here beyond the caller-supplied text; the server applies the
same credential filter before calling add().
"""
from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional


class CandidateStore:
    def __init__(self, path: str):
        self.path = path

    def _append(self, event: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
            fh.flush()

    def add(self, text: str, tags: Optional[List[str]] = None, state_key: str = "",
            reason: str = "low confidence / unverified", source: str = "auto") -> Dict[str, Any]:
        rec = {
            "event": "add",
            "id": "cand-" + uuid.uuid4().hex[:12],
            "created_at": time.time(),
            "text": str(text),
            "tags": list(tags or []),
            "state_key": str(state_key or ""),
            "reason": str(reason or ""),
            "source": str(source or "auto"),
            "status": "candidate",
        }
        self._append(rec)
        return rec

    def _replay(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        latest: Dict[str, Dict[str, Any]] = {}
        try:
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("event") == "add" and ev.get("id"):
                        latest[str(ev["id"])] = dict(ev)
                    elif ev.get("event") == "status" and str(ev.get("id")) in latest:
                        latest[str(ev["id"])].update({
                            "status": ev.get("status", "closed"),
                            "closed_at": ev.get("at", time.time()),
                            "closed_reason": ev.get("reason", ""),
                        })
                        if ev.get("memory_id") is not None:
                            latest[str(ev["id"])]["memory_id"] = ev.get("memory_id")
        except OSError:
            return []
        return sorted(latest.values(), key=lambda r: r.get("created_at", 0), reverse=True)

    def list(self, limit: int = 50, include_closed: bool = False) -> List[Dict[str, Any]]:
        rows = [r for r in self._replay()
                if include_closed or r.get("status") == "candidate"]
        return rows[:max(1, int(limit))]

    def get(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        for r in self._replay():
            if r.get("id") == candidate_id:
                return r
        return None

    def close(self, candidate_id: str, status: str, reason: str = "",
              memory_id: Optional[int] = None) -> bool:
        cur = self.get(candidate_id)
        if cur is None:
            return False
        ev = {"event": "status", "id": candidate_id, "status": status,
              "at": time.time(), "reason": reason}
        if memory_id is not None:
            ev["memory_id"] = memory_id
        self._append(ev)
        return True
