"""MIR State timeline sidecar for FlyMemory 2.0.

Rebuildable from the existing MemoryEntry fields (no pickle format change):
an entry with a non-empty `state_key` and `state_value` contributes one version:
    (valid_from, valid_to, value, trust, source, memory_id, text)

Resolvers:
  current  -> latest version by valid_from (optionally trust-filtered)
  initial  -> earliest version
  at_time  -> latest version valid at a timestamp (valid_from <= t < valid_to)
  history  -> all versions in order

The raw store remains the source of truth; this module is a pure projection and
never mutates MemoryEntry objects.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

TRUST_RANK = {"A": 0, "T": 1, "U": 2}
MODES = ("current", "initial", "at_time", "history")


def trust_of_source(source: str) -> str:
    if source == "hook":
        return "U"
    if source in ("auto", "import"):
        return "T"
    return "A"


def trust_of_entry(entry: Any) -> str:
    explicit = getattr(entry, "trust", None)
    if explicit in TRUST_RANK:
        return explicit
    return trust_of_source(str(getattr(entry, "source", "model") or "model"))


def parse_time(value: Any) -> Optional[float]:
    """Accept epoch seconds or ISO-ish local date/time strings; None -> None."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        try:
            return dt.timestamp()
        except OSError:
            return dt.replace(tzinfo=timezone.utc).timestamp() if dt.tzinfo is None else dt.timestamp()
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).timestamp()
        except ValueError:
            continue
    raise ValueError(f"unrecognized time: {value!r}")


def build_state_timeline(memories: Iterable[Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Project state_key entries into a key -> chronological list of version dicts."""
    mems = list(memories)
    by_id = {getattr(m, "memory_id", None): m for m in mems}
    timeline: Dict[str, List[Dict[str, Any]]] = {}
    for m in mems:
        key = getattr(m, "state_key", None)
        value = getattr(m, "state_value", None)
        if not key or value is None:
            continue
        vf = getattr(m, "valid_from", None)
        if vf is None:
            vf = getattr(m, "timestamp", None) or 0.0
        vt = getattr(m, "valid_to", None)
        sup = getattr(m, "superseded_by", None)
        if vt is None and sup is not None:
            target = by_id.get(sup)
            if target is not None:
                vt = getattr(target, "valid_from", None)
                if vt is None:
                    vt = getattr(target, "timestamp", None)
        mid = getattr(m, "memory_id", None)
        rec = {
            "key": str(key),
            "value": str(value),
            "valid_from": float(vf or 0.0),
            "valid_to": float(vt) if vt is not None else None,
            "trust": trust_of_entry(m),
            "source": str(getattr(m, "source", "") or ""),
            "memory_id": mid,
            "text": str(getattr(m, "text", "") or ""),
            "tags": list(getattr(m, "tags", []) or []),
        }
        timeline.setdefault(str(key), []).append(rec)
    for group in timeline.values():
        group.sort(key=lambda r: (r["valid_from"], r["memory_id"] if isinstance(r["memory_id"], int) else 0))
    return timeline


def filter_trust(records: List[Dict[str, Any]], min_trust: str = "A") -> List[Dict[str, Any]]:
    mt = str(min_trust or "A").upper()
    if mt not in TRUST_RANK:
        raise ValueError(f"min_trust must be one of U/T/A, got {min_trust!r}")
    floor = TRUST_RANK[mt]
    return [r for r in records if TRUST_RANK.get(str(r.get("trust", "A")), 0) >= floor]


def resolve_state(timeline: Dict[str, List[Dict[str, Any]]], state_key: str,
                  mode: str = "current", at_time: Any = None,
                  min_trust: str = "A") -> Any:
    """Return one version dict (or None), or a list for mode='history'."""
    mode = str(mode or "current").lower()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    recs = filter_trust(timeline.get(str(state_key), []), min_trust)
    if mode == "history":
        if at_time not in (None, ""):
            t = parse_time(at_time)
            recs = [r for r in recs if r["valid_from"] <= t]
        return recs
    if not recs:
        return None
    if mode == "current":
        return recs[-1]
    if mode == "initial":
        return recs[0]
    t = parse_time(at_time)
    if t is None:
        raise ValueError("mode='at_time' requires at_time")
    eligible = [r for r in recs
                if r["valid_from"] <= t and (r["valid_to"] is None or t < r["valid_to"])]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (r["valid_from"], r["memory_id"] if isinstance(r["memory_id"], int) else 0))


def timeline_stats(timeline: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    keys = len(timeline)
    versions = sum(len(v) for v in timeline.values())
    trust = {"U": 0, "T": 0, "A": 0}
    overlaps = 0
    gaps = 0
    max_versions = 0
    for group in timeline.values():
        max_versions = max(max_versions, len(group))
        for r in group:
            trust[r.get("trust", "A")] = trust.get(r.get("trust", "A"), 0) + 1
        for a, b in zip(group, group[1:]):
            if a.get("valid_to") is not None and a["valid_to"] > b["valid_from"] + 1e-6:
                overlaps += 1
            if b["valid_from"] > a["valid_from"] and a.get("valid_to") is not None and b["valid_from"] > a["valid_to"] + 1e-6:
                gaps += 1
    return {"keys": keys, "versions": versions, "max_versions_per_key": max_versions,
            "trust": trust, "overlaps": overlaps, "gaps": gaps}
