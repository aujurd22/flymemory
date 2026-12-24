"""FlyMemory v3 MCP Server — smart memory with auto-dedup, semantic search, and decay.

Tools:
  flymemory_remember(text, tags) → store (auto-dedup via semantic similarity)
  flymemory_recall(query, top_k) → semantic search with decay weighting
  flymemory_stats() → statistics including decay info
  flymemory_cleanup() → remove memories that have decayed below threshold

两种运行模式：
  python mcp_v3.py            → stdio（默认，行为与旧版一致）
  python mcp_v3.py --http     → streamable-http 常驻服务（127.0.0.1:8765/mcp），
                                所有会话共享一份模型与记忆，连接毫秒级；
                                端口已被占用时直接退出（幂等，适合开机自启）。
"""
import sys, os, json, pickle, time, socket, argparse, threading, re
import numpy as np
_here = os.path.dirname(os.path.abspath(__file__))
# 包目录与其父目录都入 path：父目录保证 `import flymemory` 成立（不依赖 PYTHONPATH），
# 包目录保证直接以脚本方式运行时也能退化为同目录导入。
sys.path.insert(0, os.path.dirname(_here))
sys.path.insert(0, _here)

# --http 常驻模式：尽早把日志落文件（pythonw 下 stderr 本为 None），
# 必须赶在 sentence_transformers/transformers 导入之前，否则它们的 logger 绑定到旧流。
if "--http" in sys.argv:
    try:
        _logf = open(os.path.join(_here, "server.log"), "a", buffering=1, encoding="utf-8", errors="replace")
    except PermissionError:  # 主日志被残留句柄锁住时退化为带 PID 的文件名
        _logf = open(os.path.join(_here, f"server.{os.getpid()}.log"), "a", buffering=1, encoding="utf-8", errors="replace")
    sys.stderr = _logf
    sys.stdout = _logf

# 模型已缓存则强制离线：HF_HUB_OFFLINE 是 huggingface_hub 导入时读取的，
# 事后再改 os.environ 无效，须在重导入前设置并同步改 constants。
try:
    from huggingface_hub import constants as _hf_constants
    if (not os.environ.get("HF_HUB_OFFLINE")
            and os.path.isdir(os.path.join(_hf_constants.HF_HUB_CACHE,
                                           "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"))):
        os.environ["HF_HUB_OFFLINE"] = "1"
        _hf_constants.HF_HUB_OFFLINE = True
except Exception:
    pass

# 关键：必须在主线程启动时就导入 sentence_transformers / torch 以及 flymemory.v3，
# 否则 FastMCP 会在工作线程里首次 import 触发 OpenBLAS/torch 死锁（v1 踩过的坑）。
# numpy 已在上方顶层 import，OpenBLAS 已在主线程初始化；这里补齐 torch 一侧。
import sentence_transformers  # noqa: F401  强制主线程导入 torch / transformers
try:
    from flymemory.v3 import SmartMemory, load, save, _get_model, _contains_credential, _embed  # noqa: F401
except ImportError:  # 无 PYTHONPATH、以脚本方式直接运行时
    from v3 import SmartMemory, load, save, _get_model, _contains_credential, _embed  # noqa: F401
try:
    from flymemory.timeline import build_state_timeline, resolve_state, timeline_stats, parse_time, filter_trust
    from flymemory.candidates import CandidateStore
except ImportError:
    from timeline import build_state_timeline, resolve_state, timeline_stats, parse_time, filter_trust
    from candidates import CandidateStore

CANDIDATES_PATH = os.path.splitext(os.path.join(os.path.dirname(__file__), "flymemory_v3.pkl"))[0] + ".candidates.jsonl"
_candidates = CandidateStore(CANDIDATES_PATH)

DB_PATH = os.path.join(os.path.dirname(__file__), "flymemory_v3.pkl")

HTTP_HOST = "127.0.0.1"
HTTP_PORT = 8765

# streamable-http 模式下多个请求并发进入工具线程，记忆与模型加载必须串行化
_mem_lock = threading.Lock()

_mem = None

def get_memory():
    global _mem
    if _mem is None:
        if os.path.exists(DB_PATH):
            _mem = load(DB_PATH)
            global _LIB_FINGERPRINT
            _LIB_FINGERPRINT = _library_fingerprint()
        else:
            _mem = SmartMemory(n_bits=4096, decay_tau=2592000.0)  # 30 天特征时间，见 v3.SmartMemory 注释
    return _mem

def _library_fingerprint():
    """(mtime_ns, size) of the library file -- the optimistic-concurrency token."""
    try:
        st = os.stat(DB_PATH)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


_LIB_FINGERPRINT = None   # as read at load time; refreshed after every save


def save_memory():
    """Persist, refusing to clobber a library another process has written.

    Two servers pointed at one library would otherwise lose writes silently, each
    holding its own in-memory copy. Anthropic's memory API guards concurrent agents
    with a content-hash precondition; the file fingerprint is the cheap equivalent.
    """
    global _LIB_FINGERPRINT
    if _mem is None: return
    current = _library_fingerprint()
    if (_LIB_FINGERPRINT is not None and current is not None
            and current != _LIB_FINGERPRINT):
        conflict = DB_PATH + ".conflict-" + time.strftime("%Y%m%d-%H%M%S")
        save(_mem, conflict)
        print("[flymemory] library changed on disk -- wrote " + conflict, flush=True)
        return
    save(_mem, DB_PATH)
    _LIB_FINGERPRINT = _library_fingerprint()

# ----- multi-app provenance -----
# One shared store is used by several host apps (ZCode, Qoder, ...). Every
# write is stamped with an "app:<name>" tag so recall can show which software
# produced an entry. The name comes from, in order: the tool argument, the
# ?app= query parameter of the HTTP MCP URL, FLYMEMORY_APP, then "unknown".
_APP_SLUG = re.compile(r"[^a-z0-9_.-]+")

def _norm_app(value: str) -> str:
    v = _APP_SLUG.sub("-", (value or "").strip().lower()).strip("-._")
    return v[:32]

def _query_app(ctx) -> str:
    try:
        request = ctx.request_context.request
        if request is not None:
            return _norm_app(request.query_params.get("app", ""))
    except Exception:
        pass
    return ""

def _resolve_app(app: str, ctx) -> str:
    return (_norm_app(app) or _query_app(ctx)
            or _norm_app(os.environ.get("FLYMEMORY_APP", "")) or "unknown")

def _app_of(entry) -> str:
    apps = [t[4:] for t in entry.tags if t.startswith("app:")]
    return "+".join(apps) if apps else "legacy"

def _stamp_app(mem, memory_id: int, app: str) -> None:
    """Add the app tag to a touched entry (merge/strengthen keeps old tags).
    Untagged entries predate provenance tracking and are marked legacy first,
    so a later restatement does not erase the fact that they came from before."""
    tag = f"app:{app}"
    for entry in mem.memories:
        if entry.memory_id == memory_id:
            if not any(t.startswith("app:") for t in entry.tags):
                entry.tags.append("app:legacy")
            if tag not in entry.tags:
                entry.tags.append(tag)
            return

from mcp.server.fastmcp import FastMCP, Context

# stateless_http=True：不跟踪会话，每个请求自包含——服务重启不会使已连接的
# ZCode 会话失效（否则报 Session not found 且客户端不会自动重连）。
mcp = FastMCP("flymemory", host=HTTP_HOST, port=HTTP_PORT, stateless_http=True, instructions="""
FlyMemory v3: long-term memory for AI agents — chunked storage, hybrid
recall (multilingual embeddings + IDF lexical boost for exact identifiers),
power-law decay, semantic dedup, and model-driven supersede (stale states
are marked by the calling model and leave the default recall).
A Hopfield associative-expansion layer is experimental (bench_hopfield.py).

Use flymemory_remember to store important findings (source=model).
Use flymemory_recall to retrieve; pass include_superseded for history queries.
Use flymemory_supersede to mark an outdated memory as replaced by a newer one.
Use flymemory_cleanup to remove fully decayed memories.

Multi-app sharing: the store is shared across host apps. Every entry carries
an app:<name> tag naming the software that wrote it (Qoder uses ?app=qoder on
its MCP URL; ZCode uses ?app=zcode). Recall output shows app=<name>; entries
created before provenance tagging show app=legacy.
""")

@mcp.tool()
def flymemory_remember(text: str, tags: str = "",
                       compartment: str = "", state_key: str = "",
                       state_value: str = "", app: str = "",
                       chunk: bool = True, timestamp: str = "",
                       force_new: bool = False, source: str = "model",
                       ctx: Context = None) -> str:
    """Store a durable fact (declarative, third-person). Use state_key/state_value for current-value facts; chunk=False keeps a long composed note as one entry. Optional timestamp (epoch/ISO) preserves original event time for imported history; force_new bypasses semantic dedup (needed when replaying historical dialogue). Lessons: compartment='lessons' and start with trigger words. Never store credentials."""
    with _mem_lock:
        mem = get_memory()
        try:
            _ts = parse_time(timestamp) if str(timestamp or "").strip() else None
        except ValueError as ex:
            return f"[REJECTED] invalid timestamp: {ex}"
        _src = str(source or "model").strip().lower()
        if _src not in ("model", "auto", "import"):
            return "[REJECTED] source must be model, auto or import"
        app_name = _resolve_app(app, ctx)
        tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
        app_tag = f"app:{app_name}"
        if app_tag not in tag_list:
            tag_list.append(app_tag)
        if not chunk:
            # One entry, whole text: a daily playbook or any deliberately composed
            # finding must not be shredded into one entry per sentence.
            single = mem.remember(text, tags=tag_list, source=_src,
                                  timestamp=_ts, force_new=bool(force_new),
                                  compartment=compartment or None,
                                  state_key=state_key or None,
                                  state_value=state_value or None)
            ids = single.get("memory_ids") or (
                [single["memory_id"]] if single.get("memory_id") is not None else [])
            result = {"action": single.get("action", "new"),
                      "counts": single.get("counts") or {"new": 1},
                      "memory_ids": ids,
                      "reason": single.get("reason", ""),
                      "novelty": single.get("novelty", 0.0)}
        else:
            result = mem.remember_text(text, tags=tag_list, source=_src,
                                   timestamp=_ts, force_new=bool(force_new),
                                   compartment=compartment or None,
                                   state_key=state_key or None,
                                   state_value=state_value or None)
        for mid in result.get("memory_ids") or []:
            _stamp_app(mem, mid, app_name)
        save_memory()
    action = result["action"]
    counts = result.get("counts") or {}
    id_str = ",".join(f"#{i}" for i in (result.get("memory_ids") or [])[:8]) or "?"
    if action == "rejected":
        if result.get("reason") == "credential-like content":
            return "[REJECTED] credential-like content never enters the library"
        return f"[REJECTED] too similar (novelty={result.get('novelty', 0):.2f})"
    kinds = [k for k in ("new", "merged", "strengthened") if counts.get(k)]
    label = " ".join(f"{k.upper()}x{counts[k]}" if counts[k] > 1 else k.upper() for k in kinds) or action.upper()
    # merged/strengthened return the EXISTING entry's id -- make that explicit,
    # models otherwise treat it as a fresh node (Phase 1.5 finding, 2026-09-23)
    if "merged" in counts or "strengthened" in counts:
        id_str += " (existing entry updated in place)"
    return f"[{label} {id_str} | app={app_name}] {text[:80]}"

@mcp.tool()
def flymemory_recall(query: str, top_k: int = 5,
                     include_superseded: bool = False,
                     compartment: str = "") -> str:
    """Hybrid semantic+lexical search over active memories. Superseded entries appear for history questions. Returns ranked (id, sim, score); use recall_block/recall_index for budgeted or full reads."""
    with _mem_lock:
        mem = get_memory()
        results = mem.recall(query, top_k=top_k,
                             include_superseded=include_superseded,
                             compartment=compartment or None)
        if not results:
            return "No relevant memories found."
        output = []
        for entry, sim, eff in results:
            decay_pct = f"decay={mem_decay_pct(entry, mem):.0f}%"
            state = "superseded" if entry.superseded_by else "active"
            output.append(f"[#{entry.memory_id} | {state} | sim={sim:.2f} | "
                          f"{_age_str(entry.timestamp)} | src={entry.source} | "
                          f"app={_app_of(entry)} | {decay_pct}] {entry.text[:80]}")
        return "\n".join(output)

def mem_decay_pct(entry, mem):
    dw = mem._decay_weight(entry)
    return dw * 100

def _age_str(ts: float) -> str:
    """相对年龄+绝对日期双标注。只有相对时长时模型需要心算换算才能
    比较新旧（实测时序混乱的成因之一）；绝对日期让"哪条更新"一眼可判。"""
    dt = time.time() - ts
    day = time.strftime("%m-%d", time.localtime(ts))
    if dt < 90:
        return f"刚刚({day})"
    if dt < 3600:
        return f"{int(dt // 60)}分钟前({day})"
    if dt < 86400:
        return f"{int(dt // 3600)}小时前({day})"
    return f"{int(dt // 86400)}天前({day})"

@mcp.tool()
def flymemory_stats() -> str:
    """Library statistics."""
    with _mem_lock:
        mem = get_memory()
        if mem.size == 0:
            return "Memory empty."
        now = time.time()
        ages = [(now - m.timestamp) / 60 for m in mem.memories]  # minutes
        access_counts = [m.access_count for m in mem.memories]
        avg_decay = np.mean([mem._decay_weight(m) for m in mem.memories])
        apps = {}
        for m in mem.memories:
            a = _app_of(m)
            apps[a] = apps.get(a, 0) + 1
        app_str = ", ".join(f"{a}={n}" for a, n in
                            sorted(apps.items(), key=lambda kv: -kv[1])[:8])
        return (f"Memories: {mem.size}, "
                f"Oldest: {max(ages):.0f}min, Newest: {min(ages):.0f}min, "
                f"Avg access count: {np.mean(access_counts):.1f}, "
                f"Avg decay weight: {avg_decay:.2f}\n"
                f"Apps: {app_str}")

@mcp.tool()
def flymemory_cleanup(min_retention: float = 0.1, protect_model_stored: bool = True) -> str:
    """Remove fully decayed memories below min_retention; protect model-stored entries by default."""
    with _mem_lock:
        mem = get_memory()
        removed = mem.decay_cleanup(min_retention, protect_model_stored=protect_model_stored)
        if removed > 0:
            save_memory()
    return f"Removed {removed} decayed memories. Remaining: {mem.size}"

@mcp.tool()
def flymemory_forget(memory_id: int) -> str:
    """Permanently delete one entry by memory_id."""
    with _mem_lock:
        mem = get_memory()
        text = mem.forget(memory_id)
        if text is not None:
            save_memory()
    if text is not None:
        return f"[FORGOT #{memory_id}] {text[:80]}"
    return f"[NOT FOUND] memory #{memory_id} does not exist"

@mcp.tool()
def flymemory_supersede(old_memory_id: int, new_memory_id: int) -> str:
    """Retire old_memory_id as replaced by new_memory_id (keeps history, hides old from default recall)."""
    with _mem_lock:
        mem = get_memory()
        ok, reason = mem.supersede(old_memory_id, new_memory_id)
        if ok:
            save_memory()
    if ok:
        return f"[SUPERSEDED] #{old_memory_id} -> #{new_memory_id} (excluded from default recall)"
    return f"[REJECTED] {reason}"

@mcp.tool()
def flymemory_session_pack(minutes: float = 180) -> str:
    """Recent-session pack: entries from the last N minutes (default 180)."""
    with _mem_lock:
        mem = get_memory()
        pack = mem.session_pack(minutes=minutes)
    return pack if pack else "Nothing to recover: no entries in the requested window."

@mcp.tool()
def flymemory_consolidate(memory_ids: list, conclusion: str, app: str = "",
                          ctx: Context = None) -> str:
    """Merge several memory ids into one conclusion; keeps evidence_ids linking to source entries."""
    with _mem_lock:
        mem = get_memory()
        app_name = _resolve_app(app, ctx)
        ids = [int(i) for i in memory_ids]
        if len(set(ids)) < 2:
            return "[REJECTED] consolidation needs at least 2 distinct memories"
        by_id = {m.memory_id: m for m in mem.memories}
        missing = [i for i in ids if i not in by_id]
        if missing:
            return f"[REJECTED] missing memory ids: {missing}"
        if _contains_credential(conclusion):
            return "[REJECTED] credential-like content in conclusion"
        # force_new: a consolidation node is a NEW entity carrying evidence —
        # letting dedup merge it into an arbitrary existing entry would retype
        # that entry and corrupt the graph (invariant added 2026-09-23)
        r = mem.remember_text(conclusion, tags=["consolidation", f"app:{app_name}"],
                              source="model", force_new=True)
        if not r.get("stored"):
            reason = r.get("reason") or "dedup rejected"
            return f"[REJECTED] conclusion not stored ({reason})"
        chunk_ids = [i for i in (r.get("memory_ids") or []) if i not in ids]
        if not chunk_ids:
            return "[REJECTED] conclusion not stored"
        # every conclusion chunk carries the full evidence list — chunking must
        # not orphans earlier pieces (multi-chunk bug fixed 2026-09-23)
        evidence = sorted(set(ids))
        for cid in chunk_ids:
            _stamp_app(mem, cid, app_name)
            entry = next(m for m in mem.memories if m.memory_id == cid)
            entry.evidence_ids = evidence
        save_memory()
        return (f"[CONSOLIDATED -> #{chunk_ids[-1]} | app={app_name}] chunks {len(chunk_ids)} "
                f"evidence: {evidence} | {conclusion[:80]}")

@mcp.tool()
def flymemory_find_conflicts(min_sim: float = 0.92, limit: int = 20) -> str:
    """List high-similarity active pairs with different text; caller decides supersede or merge."""
    with _mem_lock:
        mem = get_memory()
        pairs = mem.find_contradiction_candidates(min_sim=min_sim, limit=limit)
    if not pairs:
        return "No contradiction candidates found."
    out = [f"CONFLICT CANDIDATES: {len(pairs)} (you decide: supersede or merge)"]
    for p in pairs:
        out.append(f"  #{p['a_id']} <-> #{p['b_id']} (sim={p['sim']}): "
                   f"{p['a_text'][:70]} <-> {p['b_text'][:70]}")
    return "\n".join(out)


@mcp.tool()
def flymemory_insights(decay_threshold: float = 0.5, limit: int = 10) -> str:
    """High-value entries whose decay weight is falling; candidates to rehearse or keep."""
    with _mem_lock:
        mem = get_memory()
        parts = []
        conflicts = mem.find_contradiction_candidates(limit=limit)
        parts.append(f"CONTRADICTION CANDIDATES: {len(conflicts)}")
        for p in conflicts:
            parts.append(f"  #{p['a_id']} <-> #{p['b_id']} (sim={p['sim']}): "
                         f"{p['a_text'][:60]} <-> {p['b_text'][:60]}")
        fading = mem.fading_valuable(decay_threshold=decay_threshold, limit=limit)
        parts.append(f"HIGH-VALUE ENTRIES FADING (dw < {decay_threshold}): "
                     f"{len(fading)}")
        for m in fading:
            parts.append(f"  [dw={mem_decay_pct(m, mem):.0f}%] {m.text[:70]}")
        return "\n".join(parts)


@mcp.tool()
def flymemory_recall_index(query: str, top_k: int = 10,
                            compartment: str = "") -> str:
    """Cheap pointer index (ids, scores, snippets); fetch full text with get_memory."""
    with _mem_lock:
        mem = get_memory()
        results = mem.recall(query, top_k=top_k,
                             compartment=compartment or None)
        if not results:
            return "No matching memories."
        out = []
        for entry, sim, _eff in results:
            out.append(f"[#{entry.memory_id} | {sim:.2f} | "
                       f"app={_app_of(entry)} | "
                       f"{_age_str(entry.timestamp)}] {entry.text[:50]}")
        return "\n".join(out)

@mcp.tool()
def flymemory_digest(buckets: int = 8, per_bucket: int = 12,
                     recent_days: float = 0.0, per_entry_chars: int = 140) -> str:
    """Compact topic-bucketed JSON digest for a macro review."""
    with _mem_lock:
        if _mem is None:
            return "[]"
        data = _mem.digest_buckets(buckets=buckets, per_bucket=per_bucket,
                                   recent_days=recent_days,
                                   per_entry_chars=per_entry_chars)
    return json.dumps(data, ensure_ascii=False)


@mcp.tool()
def flymemory_clusters(min_sim: float = 0.86, limit: int = 10, min_size: int = 3,
                       max_size: int = 8, pool_limit: int = 0,
                       offset: int = 0) -> str:
    """JSON groups of 3+ live entries that look like one fact (candidates for a cluster merge)."""
    with _mem_lock:
        if _mem is None:
            return "[]"
        groups = _mem.find_clusters(min_sim=min_sim, limit=limit, min_size=min_size,
                                    max_size=max_size, pool_limit=pool_limit,
                                    offset=offset)
    return json.dumps(groups, ensure_ascii=False)


@mcp.tool()
def flymemory_vacuum(older_than_days: float = 30.0, apply: bool = False) -> str:
    """Permanently drop entries retired longer than older_than_days; apply=false only reports."""
    global _mem
    with _mem_lock:
        if _mem is None:
            return "[NO-STORE] service is not ready"
        report = _mem.vacuum(older_than_days=older_than_days, apply=apply)
        if apply and report["removed"]:
            save_memory()
            # every derived index is stale now; reload on the next request
            _mem = None
    lines = [f"VACUUM ({'applied' if apply else 'report only'})",
             f"  retired older than {report['cutoff_days']:.0f}d : {report['candidates']}",
             f"  removed                        : {report['removed']}",
             f"  entries                        : {report['before']} -> {report['after']}"]
    if report["ids"]:
        lines.append("  sample ids: " + ", ".join(f"#{i}" for i in report["ids"][:10]))
    return "\n".join(lines)


@mcp.tool()
def flymemory_conflict_pairs(min_sim: float = 0.80, limit: int = 20,
                             pool_limit: int = 8000, offset: int = 0) -> str:
    """JSON list of near-duplicate or contradiction pairs for a merge pass."""
    with _mem_lock:
        if _mem is None:
            return "[]"
        pairs = _mem.find_contradiction_candidates(
            min_sim=min_sim, limit=limit, pool_limit=pool_limit, offset=offset)
    return json.dumps(pairs, ensure_ascii=False)


@mcp.tool()
def flymemory_organize(apply: bool = False, min_sim: float = 0.80,
                       limit: int = 40) -> str:
    """Housekeeping: retire stale same-state versions and exact duplicates; near duplicates are only reported. apply=false shows the ledger."""
    with _mem_lock:
        if _mem is None:
            return "[NO-STORE] service is not ready"
        report = _mem.organize(apply=apply, min_sim=min_sim, limit=limit)
        if apply and (report["stale_states"] or report["exact_dups"]):
            save_memory()
    lines = [f"ORGANIZE ({'applied' if apply else 'report only'})",
             f"  stale entity states : {report['stale_states']}",
             f"  exact duplicates    : {report['exact_dups']}",
             f"  live entries        : {report['live_before']} -> {report['live_after']}",
             f"  reported pairs      : {len(report['candidates'])} (never auto-applied)"]
    if report["stale_state_ids"]:
        lines.append("  stale ids: " + ", ".join(f"#{i}" for i in report["stale_state_ids"][:12]))
    if report["exact_dup_ids"]:
        lines.append("  dup ids  : " + ", ".join(f"#{i}" for i in report["exact_dup_ids"][:12]))
    for pair in report["candidates"][:5]:
        lines.append(f"  ~ #{pair['a_id']} <-> #{pair['b_id']} sim={pair['sim']}: "
                     f"{pair['a_text'][:50]} | {pair['b_text'][:50]}")
    return "\n".join(lines)


@mcp.tool()
def flymemory_redact(memory_id: int) -> str:
    """Scrub credentials from one entry in place while keeping the audit trail."""
    with _mem_lock:
        if _mem is None:
            return "[NO-STORE] service is not ready"
        ok, message = _mem.redact(int(memory_id))
        if ok:
            save_memory()
        return ("[REDACTED] " if ok else "[NO-OP] ") + message


@mcp.tool()
def flymemory_wiki(query: str = "", limit: int = 40, compartment: str = "") -> str:
    """Render the live store as a current-truth page (entity state, topic groups, recent/popular)."""
    with _mem_lock:
        if _mem is None:
            return "[NO-STORE] service is not ready"
        live = [m for m in _mem.memories if m.superseded_by is None]
        if compartment:
            wanted = "comp:" + compartment
            live = [m for m in live if wanted in (m.tags or [])]
        if not live:
            return "No live memories."
        ranked = live
        if query:
            try:
                order = {e.memory_id: sim for e, sim, _ in _mem.recall(query, top_k=max(1, limit * 2))}
            except Exception:
                order = {}
            ranked = sorted(live, key=lambda m: (-order.get(m.memory_id, 0.0), -m.timestamp))

        def line(m, prefix=""):
            stamp = time.strftime("%Y-%m-%d", time.localtime(m.timestamp))
            body = (m.text or "").replace("\n", " ")[:160]
            return prefix + f"[#{m.memory_id} | {stamp}] " + body

        out = ["# 当前真相（由库派生，非权威）", ""]
        states = [m for m in ranked if getattr(m, "state_key", None)][:limit]
        if states:
            out.append("## 实体当前状态")
            for m in states:
                out.append(f"- `{m.state_key}` = {m.state_value or m.text[:80]}  " + line(m))
            out.append("")
        groups = {}
        for m in ranked[:limit * 3]:
            for tag in (m.tags or []):
                if isinstance(tag, str) and tag.startswith("comp:"):
                    groups.setdefault(tag[5:], []).append(m)
                    break
        if groups:
            out.append("## 按主题")
            for name, items in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:6]:
                out.append(f"### {name} ({len(items)})")
                for m in items[:6]:
                    out.append(line(m, "  "))
            out.append("")
        out.append("## 最近 / 最常用")
        recent = sorted(live, key=lambda m: (-(m.access_count or 0), -m.timestamp))[:limit]
        for m in recent:
            out.append(line(m))
        out.append("")
        out.append(f"_live={len(live)}, shown={len(recent)}_")
        return "\n".join(out)


@mcp.tool()
def flymemory_recall_block(query: str, budget_chars: int = 14000,
                           per_entry_chars: int = 900, top_k: int = 50,
                           include_parents: bool = True,
                           parent_share: float = 0.30,
                           parent_window_s: float = 300.0,
                           parent_max_entries: int = 20,
                           include_neighbors: bool = True,
                           neighbor_share: float = 0.12,
                           neighbor_hits: int = 2,
                           neighbor_window: int = 2,
                           neighbor_window_s: float = 5.0,
                           parity_format: bool = True,
                           include_lineage: bool = True,
                           lineage_share: float = 0.2,
                           diversity: float = 0.2,
                           group_penalty: float = 0.1,
                           include_components: bool = True,
                           components_share: float = 0.15,
                           components_top_k: int = 6,
                           components_min_sim: float = 0.4) -> str:
    """Budget-aware recall: top hits + supersession history + capture batches + local neighbor chunks, packed to budget_chars. First line is top_sim. include_parents/include_neighbors/include_lineage control the extra sections."""
    from recall_block import (pack, group_by_batch, batch_key, app_tag, diverse_order, group_of,
                              load_components, rank_components)
    with _mem_lock:
        mem = get_memory()
        results = mem.recall(query, top_k=max(1, min(int(top_k), 100)))
        if not results:
            return "top_sim=0.00\nNo matching memories."
        raw_results = results
        best = results[0][1]
        if parity_format:
            # Explicit compatibility profile matching the research read context:
            # dated fine labels -> 3 session parents (first 1500 chars) -> 2 local
            # +-2 chunk neighbors (last 1100 chars), no diversity reordering.
            from recall_block import batch_key as _bk
            def _date_label(ts):
                s = time.strftime("%I:%M %p on %d %B, %Y", time.localtime(float(ts or 0)))
                s = s.replace(" AM", " am").replace(" PM", " pm")
                import re as _re
                s = _re.sub(r"(?<= on )0(\d)", r"\1", s)
                return s
            _ents = []
            def _entry_label(_e):
                _m = re.match(r"^\[([^\]]+)\]", str(getattr(_e, "text", "") or ""))
                _orig = _m.group(1) if _m and re.search(r"\d{4}|[A-Za-z]{3}", _m.group(1)) else ""
                return _orig or _date_label(_e.timestamp)
            for _e, _sim, _eff in raw_results[:max(1, int(top_k))]:
                _ents.append((f"[#{_e.memory_id} | {_sim:.2f} | {_entry_label(_e)}]", _e.text))
            _scale = max(0.1, min(1.0, float(budget_chars) / 13000.0))
            _fine_budget = max(400, int(5900 * _scale))
            _parent_chars = max(200, int(1500 * _scale))
            _neighbor_chars = max(200, int(1100 * _scale))
            _fine_block, _ = pack(_ents, budget_chars=_fine_budget, per_entry_chars=900)
            _parts = [f"top_sim={best:.2f}", "Memory (sentence-level hits):\n" + _fine_block]
            _batches = group_by_batch([(e, s) for e, s, _ in raw_results], window_s=max(1.0, float(parent_window_s)), parents=3)
            _pblocks = []
            for _key, _sim in _batches:
                _mem = [m for m in mem.memories if m.superseded_by is None
                        and _bk(app_tag(m), m.timestamp, window_s=max(1.0, float(parent_window_s))) == _key]
                _mem.sort(key=lambda m: (m.timestamp, m.memory_id))
                if len(_mem) < 1:
                    continue
                _body = "\n".join(re.sub(r"^\[[^\]]+\]\s*", "", m.text) for m in _mem)
                _stamp = time.strftime("%I:%M %p on %d %B, %Y", time.localtime(float(_mem[0].timestamp or 0))).replace(" AM", " am").replace(" PM", " pm")
                _pblocks.append(f"[session {_stamp}]\n" + _body[:_parent_chars])
            if _pblocks:
                _parts.append("Sessions those hits came from (wider context):\n" + "\n\n".join(_pblocks))
            _nblocks = []
            for _hit, _sim, _eff in raw_results[:max(1, int(neighbor_hits))]:
                _key = _bk(app_tag(_hit), _hit.timestamp, window_s=max(1.0, float(neighbor_window_s)))
                _mem = [m for m in mem.memories if m.superseded_by is None
                        and _bk(app_tag(m), m.timestamp, window_s=max(1.0, float(neighbor_window_s))) == _key]
                _mem.sort(key=lambda m: (m.timestamp, m.memory_id))
                _pos = next((i for i, m in enumerate(_mem) if m.memory_id == _hit.memory_id), None)
                if _pos is None:
                    continue
                _kw = max(0, int(neighbor_window))
                _body = "\n".join(m.text for m in _mem[max(0, _pos - _kw):min(len(_mem), _pos + _kw + 1)])[:_neighbor_chars]
                _nblocks.append(f"[neighbors of hit #{_hit.memory_id} | sim={_sim:.2f}]\n" + _body)
            if _nblocks:
                _parts.append("Neighboring chunks around top hits:\n" + "\n\n".join(_nblocks))
            return "\n".join(_parts)
        if diversity or group_penalty:
            sims = [float(sim) for _entry, sim, _eff in results]
            embeddings = [getattr(entry, "embedding", None)
                          for entry, _sim, _eff in results]
            groups = [group_of(entry) for entry, _sim, _eff in results]
            order = diverse_order(sims, embeddings, groups,
                                  redundancy_penalty=diversity,
                                  group_penalty=group_penalty)
            results = [results[i] for i in order]
        used_ids = {entry.memory_id for entry, _sim, _eff in results}
        neighbor_groups = []
        if include_neighbors and results:
            nwin = max(1.0, float(neighbor_window_s))
            kw = max(0, int(neighbor_window))
            seen_nb = set()
            for hit_entry, hit_sim, _eff in raw_results[:max(1, int(neighbor_hits))]:
                key = batch_key(app_tag(hit_entry), hit_entry.timestamp, window_s=nwin)
                members = [m for m in mem.memories
                           if m.superseded_by is None
                           and batch_key(app_tag(m), m.timestamp, window_s=nwin) == key]
                members.sort(key=lambda m: (m.timestamp, m.memory_id))
                pos = next((i for i, m in enumerate(members) if m.memory_id == hit_entry.memory_id), None)
                if pos is None:
                    continue
                chosen = members[max(0, pos - kw): min(len(members), pos + kw + 1)]
                if len(chosen) < 2:
                    continue
                sig = tuple(m.memory_id for m in chosen)
                if sig in seen_nb:
                    continue
                seen_nb.add(sig)
                neighbor_groups.append((hit_entry, hit_sim, chosen))
        lineage_entries = []
        if include_lineage:
            reverse = {}
            for m in mem.memories:
                if m.superseded_by is not None:
                    reverse.setdefault(m.superseded_by, []).append(m)
            seen_lineage = set()
            for entry, _sim, _eff in results:
                if entry.memory_id not in reverse:
                    continue
                chain = mem.lineage(entry.memory_id) if hasattr(mem, "lineage") else []
                for old in chain[:-1]:
                    if old.memory_id in used_ids or old.memory_id in seen_lineage:
                        continue
                    seen_lineage.add(old.memory_id)
                    stamp = time.strftime(
                        "%Y-%m-%d",
                        time.localtime(old.valid_from or old.timestamp or 0.0))
                    label = (f"[history #{old.memory_id} | {stamp} | "
                             f"replaced by #{entry.memory_id}]")
                    lineage_entries.append((label, old.text))
        has_lineage = bool(lineage_entries)
        component_entries = []
        if include_components:
            cdata = load_components(DB_PATH)
            if cdata and cdata.get("components"):
                try:
                    q_emb = _embed(query)
                    ranked = rank_components(
                        q_emb, cdata["components"], top_k=components_top_k,
                        min_sim=components_min_sim, redundancy_penalty=diversity,
                        group_penalty=group_penalty)
                    if ranked:
                        top_comp_sim = ranked[0][0]
                        ranked = [item for item in ranked
                                  if item[0] >= max(components_min_sim, top_comp_sim - 0.2)]
                    for sim, comp in ranked:
                        ev = comp.get("evidence_ids") or []
                        evs = ",".join("#%s" % i for i in ev[:4])
                        label = ("[component | %.2f | group=%s%s]"
                                 % (sim, comp.get("group") or "other",
                                    " | evidence=" + evs if evs else ""))
                        component_entries.append((label, comp.get("text", "")))
                except Exception:
                    component_entries = []
        has_components = bool(component_entries)
        has_neighbors = bool(neighbor_groups)
        reserved_extra = ((neighbor_share if has_neighbors else 0.0)
                          + (lineage_share if has_lineage else 0.0)
                          + (components_share if has_components else 0.0))
        if include_parents:
            parent_budget = int(budget_chars * parent_share)
            fine_budget = int(budget_chars * max(0.1, 1.0 - parent_share - reserved_extra))
        else:
            parent_budget = 0
            fine_budget = int(budget_chars * max(0.1, 1.0 - reserved_extra))
        entries = []
        for entry, sim, _eff in results:
            topic = group_of(entry)
            extra = f" | group={topic[5:]}" if topic.startswith("comp:") else ""
            label = (f"[#{entry.memory_id} | {sim:.2f} | app={_app_of(entry)} | "
                     f"{_age_str(entry.timestamp)}{extra}]")
            entries.append((label, entry.text))
        block, stats = pack(entries, budget_chars=max(400, fine_budget),
                            per_entry_chars=per_entry_chars)
        parts = [f"top_sim={best:.2f}", block]
        if has_lineage:
            hist_block, _ = pack(
                lineage_entries,
                budget_chars=max(200, int(budget_chars * lineage_share)),
                per_entry_chars=240,
                header="[lifecycle: {taken} earlier states, {used} chars]")
            parts.append(hist_block)
        if has_components:
            comp_block, _ = pack(
                component_entries,
                budget_chars=max(200, int(budget_chars * components_share)),
                per_entry_chars=240,
                header="[components: {taken} derived facts, {used} chars]")
            parts.append(comp_block)
        if has_neighbors:
            nb_budget = int(budget_chars * neighbor_share)
            per_nb = max(240, nb_budget // max(1, len(neighbor_groups)))
            for hit_entry, hit_sim, members in neighbor_groups:
                body = "\n".join(f"#{m.memory_id}: {m.text}" for m in members)[:per_nb]
                stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(hit_entry.timestamp or 0.0))
                parts.append(f"[neighbors of hit #{hit_entry.memory_id} | batch={stamp} | sim={hit_sim:.2f}]\n{body}")
        if include_parents:
            window = max(1.0, float(parent_window_s))
            batches = group_by_batch([(e, s) for e, s, _ in raw_results],
                                    window_s=window)
            for key, _sim in batches:
                # A single 5-minute window often holds one entry on a quiet day, so
                # widen until the batch has something to show (bounded cascade).
                members = []
                for span in (window, window * 6, window * 24):
                    members = [m for m in mem.memories
                               if m.superseded_by is None
                               and app_tag(m) == key[0]
                               and int(m.timestamp // span) == int(key[1] * window // span)]
                    if len(members) >= 2:
                        break
                if len(members) < 2:
                    continue
                center = (key[1] + 0.5) * window
                members.sort(key=lambda m: abs(m.timestamp - center))
                members = members[:max(2, int(parent_max_entries))]
                body = "\n".join(m.text for m in members)[:max(300, parent_budget // max(1, len(batches)))]
                stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(members[0].timestamp))
                parts.append(f"[capture batch {stamp} · {len(members)} entries]\n{body}")
        return "\n".join(parts)

@mcp.tool()
def flymemory_get_memory(memory_id: int) -> str:
    """Full text and metadata of one memory_id."""
    with _mem_lock:
        mem = get_memory()
        for m in mem.memories:
            if m.memory_id == memory_id:
                meta = [f"#{m.memory_id}", f"src={m.source}",
                        f"app={_app_of(m)}", f"age={_age_str(m.timestamp)}"]
                if m.superseded_by:
                    meta.append(f"SUPERSEDED by #{m.superseded_by}")
                return f"[{' | '.join(meta)}]\n" + m.text
        return f"memory #{memory_id} not found"


@mcp.tool()
def flymemory_state_lookup(state_key: str) -> str:
    """Current entry for a state_key."""
    with _mem_lock:
        mem = get_memory()
        m = mem.state_lookup(state_key)
        if m is None:
            return f"No active state for key [{state_key}]."
        vf = _age_str(m.valid_from or m.timestamp)
        return (f"[{state_key}] CURRENT: {m.text} "
                f"(since {vf})")

@mcp.tool()
def flymemory_state_history(state_key: str) -> str:
    """All entries for a state_key, chronological (current last)."""
    with _mem_lock:
        mem = get_memory()
        hist = mem.state_history(state_key)
        if not hist:
            return f"No history for key [{state_key}]."
        out = [f"STATE HISTORY: {state_key} ({len(hist)} entries)"]
        for m in hist:
            tag = ("CURRENT" if m.superseded_by is None
                   else f"superseded by #{m.superseded_by}")
            out.append(f"  [{_age_str(m.valid_from or m.timestamp)} | "
                       f"{tag}] {m.text[:90]}")
        return "\n".join(out)


def _fmt_epoch(ts):
    if ts is None:
        return "now"
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(ts)))
    except Exception:
        return str(ts)


@mcp.tool()
def flymemory_state_resolve(state_key: str, mode: str = "current", at_time: str = "",
                            min_trust: str = "A") -> str:
    """Resolve a state_key's version timeline: current/initial/at_time/history (optionally trust floor U/T/A)."""
    with _mem_lock:
        mem = get_memory()
        try:
            tline = build_state_timeline(mem.memories)
            mode_l = str(mode or "current").lower()
            tm = parse_time(at_time) if str(at_time or "").strip() else None
            result = resolve_state(tline, state_key, mode_l, tm, min_trust)
        except ValueError as e:
            return f"[REJECTED] {e}"
    suffix = f" at_time={at_time}" if mode_l == "at_time" else ""
    if not result:
        return f"No state version for key [{state_key}] ({mode_l}{suffix}, min_trust={str(min_trust).upper()})."
    if mode_l == "history":
        out = [f"STATE TIMELINE: {state_key} ({len(result)} versions, min_trust={str(min_trust).upper()})"]
        for r in result:
            out.append(f"  {_fmt_epoch(r['valid_from'])} -> {_fmt_epoch(r['valid_to'])} | "
                       f"trust={r['trust']} | memory #{r['memory_id']} | source={r['source']} | {r['value']}")
        return "\n".join(out)
    r = result
    return (f"[{state_key}] {mode_l.upper()}{suffix}: {r['value']} "
            f"(memory #{r['memory_id']}, trust={r['trust']}, source={r['source']}, "
            f"valid_from={_fmt_epoch(r['valid_from'])}, valid_to={_fmt_epoch(r['valid_to'])})")


@mcp.tool()
def flymemory_timeline_stats() -> str:
    """Summarize state-version timeline: keys, versions, trust split, overlaps/gaps."""
    with _mem_lock:
        mem = get_memory()
        st = timeline_stats(build_state_timeline(mem.memories))
    tr = st["trust"]
    return (f"STATE TIMELINE STATS: keys={st['keys']} versions={st['versions']} "
            f"max_versions/key={st['max_versions_per_key']} trust(U/T/A)={tr.get('U',0)}/{tr.get('T',0)}/{tr.get('A',0)} "
            f"overlaps={st['overlaps']} gaps={st['gaps']}")


@mcp.tool()
def flymemory_candidate_add(text: str, tags: str = "", state_key: str = "",
                            reason: str = "low confidence / unverified", app: str = "",
                            ctx: Context = None) -> str:
    """Put uncertain/unverified memory in the append-only quarantine (never recalled until promoted)."""
    if not str(text or "").strip():
        return "[REJECTED] empty candidate text"
    if _contains_credential(text):
        return "[REJECTED] credential-like content never enters candidates"
    with _mem_lock:
        tag_list = [x.strip() for x in tags.split(",") if x.strip()] if tags else []
        try:
            app_name = _resolve_app(app, ctx)
            tag = f"app:{app_name}"
            if tag not in tag_list:
                tag_list.append(tag)
        except Exception:
            pass
        rec = _candidates.add(text, tags=tag_list, state_key=state_key, reason=reason)
        return f"[CANDIDATE {rec['id']} | tags={','.join(tag_list) or '-'}] {str(text)[:80]}"


@mcp.tool()
def flymemory_candidate_list(limit: int = 50, include_closed: bool = False) -> str:
    """List quarantine candidates (append-only; optional closed/promoted/dropped)."""
    rows = _candidates.list(limit=limit, include_closed=include_closed)
    if not rows:
        return "No candidate memories."
    out = [f"CANDIDATE MEMORIES: {len(rows)} (include_closed={include_closed})"]
    for r in rows:
        sk = f" | key={r['state_key']}" if r.get("state_key") else ""
        mid = f" | memory #{r['memory_id']}" if r.get("memory_id") is not None else ""
        out.append(f"  [{r['id']} | {r.get('status','candidate')}{mid} | {_age_str(r.get('created_at', 0))}"
                   f"{sk}] {str(r.get('text',''))[:90]} ({r.get('reason','')})")
    return "\n".join(out)


@mcp.tool()
def flymemory_candidate_drop(candidate_id: str, reason: str = "dropped") -> str:
    """Close a quarantine candidate as dropped (append-only audit)."""
    cur = _candidates.get(candidate_id)
    if cur is None:
        return f"candidate {candidate_id} not found"
    if cur.get("status") != "candidate":
        return f"[REJECTED] candidate {candidate_id} is already {cur.get('status')}"
    _candidates.close(candidate_id, "dropped", reason=reason)
    return f"[CANDIDATE DROPPED] {candidate_id}"


@mcp.tool()
def flymemory_candidate_promote(candidate_id: str, tags: str = "") -> str:
    """Promote a quarantine candidate into main memory (source=auto/T), keeping audit."""
    with _mem_lock:
        cur = _candidates.get(candidate_id)
        if cur is None:
            return f"candidate {candidate_id} not found"
        if cur.get("status") != "candidate":
            return f"[REJECTED] candidate {candidate_id} is already {cur.get('status')}"
        text = str(cur.get("text", ""))
        if not text.strip():
            return "[REJECTED] empty candidate"
        if _contains_credential(text):
            return "[REJECTED] credential-like content never enters the library"
        mem = get_memory()
        all_tags = list(cur.get("tags") or [])
        all_tags.extend(x.strip() for x in tags.split(",") if x.strip())
        all_tags = list(dict.fromkeys(all_tags + ["candidate-promoted"]))
        res = mem.remember_text(text, tags=all_tags, source="auto",
                                state_key=cur.get("state_key") or None,
                                state_value=None if not cur.get("state_key") else text)
        ids = res.get("memory_ids") or ([res["memory_id"]] if res.get("memory_id") is not None else [])
        mid = ids[0] if ids else None
        _candidates.close(candidate_id, "promoted", reason="reviewed", memory_id=mid)
        save_memory()
    return f"[CANDIDATE PROMOTED] {candidate_id} -> memory #{mid} (source=auto/T) {text[:70]}"


@mcp.tool()
def flymemory_auto(context: str, response: str = "", app: str = "",
                   ctx: Context = None) -> str:
    """Convenience auto-memory: append a short note about the given context; returns stored ids."""
    with _mem_lock:
        mem = get_memory()
        app_name = _resolve_app(app, ctx)
        output_parts = []

        recalled_ids = set()
        # ===== RECALL: find relevant memories =====
        recall_parts = []          # defined for EVERY path: the final hint
        # check below reads it unconditionally (parallel-session finding,
        # 2026-10-17: empty-library first run raised NameError here)
        if mem.size > 0:
            results = mem.recall(context, top_k=3)
            if results:
                for entry, sim, eff in results:
                    if sim > 0.4:  # only report meaningful matches
                        recalled_ids.add(entry.memory_id)
                        recall_parts.append(f"  [#{entry.memory_id} | {sim:.2f} | "
                                            f"app={_app_of(entry)} | "
                                            f"{_age_str(entry.timestamp)}] {entry.text[:80]}")
                if recall_parts:
                    output_parts.append("RECALLED MEMORIES:")
                    output_parts.extend(recall_parts)
                else:
                    output_parts.append("RECALL: no relevant memories for this topic.")
            else:
                output_parts.append("RECALL: memory empty.")
        else:
            output_parts.append("RECALL: memory empty (first use).")

        # ===== RECENT channel: compression protection for the working thread =====
        # Pure recency, independent of similarity — deictic references ("that
        # thing from just now") survive compaction through this block.
        recent = [m for m in mem.recent(minutes=90, limit=6)
                  if m.memory_id not in recalled_ids]
        if recent:
            output_parts.append("RECENT CONTEXT (last ~90 min):")
            output_parts.extend(f"  [#{m.memory_id} | app={_app_of(m)} | "
                                f"{_age_str(m.timestamp)}] {m.text[:70]}" for m in recent)

        # ===== Progressive-disclosure hint (round-7 review finding) =====
        # Models default to re-searching the web when a recalled one-liner is
        # thin, even though the full text is one flymemory_get_memory(id)
        # away. Say it once per injection so cross-session details get
        # expanded instead of re-fetched.
        if recall_parts or recent:
            output_parts.append(
                "HINT: entries above are one-line summaries; fetch full text "
                "with flymemory_get_memory(memory_id) before re-searching the "
                "web for something already in memory.")

        # ===== STORE: store this interaction if novel =====
        combined_text = context
        if response:
            combined_text = f"{context} ||| {response}"
        result = mem.remember_text(combined_text, tags=["auto", f"app:{app_name}"],
                                   source="hook")
        for mid in result.get("memory_ids") or []:
            _stamp_app(mem, mid, app_name)
        save_memory()

    action = result["action"]
    if action == "rejected":
        output_parts.append("STORED: [SKIPPED] (not novel enough)")
    else:
        counts = result.get("counts") or {}
        kinds = [k for k in ("new", "merged", "strengthened") if counts.get(k)]
        label = "+".join(f"{k.upper()}x{counts[k]}" if counts[k] > 1 else k.upper() for k in kinds) or action.upper()
        id_str = ",".join(f"#{i}" for i in (result.get("memory_ids") or [])[:8])
        output_parts.append(f"STORED: [{label} {id_str} | app={app_name}] {context[:60]}")

    return "\n".join(output_parts)

def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0

def main():
    parser = argparse.ArgumentParser(description="FlyMemory v3 MCP server")
    parser.add_argument("--http", action="store_true",
                        help="run as persistent streamable-http server instead of stdio")
    parser.add_argument("--port", type=int, default=HTTP_PORT)
    args = parser.parse_args()

    if args.http:
        if port_in_use(HTTP_HOST, args.port):
            # 幂等：常驻实例已在运行（如开机自启 + 手动启动撞车）就直接退出
            if sys.stderr:
                sys.stderr.write(f"[flymemory] {HTTP_HOST}:{args.port} already in use, exiting.\n")
            sys.exit(0)
        # 日志重定向与离线判定已在模块顶部完成（须先于重导入）

        def _warmup():
            with _mem_lock:
                get_memory()
                try:
                    _get_model()
                except Exception as e:  # 离线等情况下跳过，首轮调用时再尝试
                    sys.stderr.write(f"[flymemory] model warmup skipped: {e}\n")

        # 常驻模式：先起服务（连接毫秒级可用），模型在后台线程预热，
        # 首个工具调用若模型未就绪会在 _mem_lock 上等待预热线程完成。
        threading.Thread(target=_warmup, daemon=True).start()
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
    else:
        # stdio 模式保持旧行为：主线程预加载 MiniLM 模型（首次会下载 all-MiniLM-L6-v2，约 80MB），
        # 避免首轮 flymemory_auto 在工作线程里下载模型导致卡顿 / 超时。
        try:
            _get_model()
        except Exception as e:  # 离线等情况下跳过，首轮调用时再尝试
            sys.stderr.write(f"[flymemory] model preload skipped: {e}\n")
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
