"""FlyMemory "dreaming": idle-time consolidation pass (v4-rfc §9).

Letta's sleep-time compute insight (arXiv 2504.13171): agents can think over
their memory during downtime, so test-time queries get pre-digested context.
FlyMemory mapping: during idle hours, re-run overlay consolidation over the
RECENT-channel window (last ~90 min of conversation) and store the distilled
entries as overlay -- engine untouched, pure post-processing.

Storage goes through the RUNNING SERVICE (HTTP jsonrpc flymemory_remember),
never by writing the pkl directly: the service holds the authoritative
in-memory copy and would overwrite any direct pkl writes on its next save.

Safety gates before anything is written:
  1. Faithfulness audit: every distilled entry is judged against the source
     turns by the LLM (bench_consolidation_audit protocol); failures dropped.
  2. Entries enter via flymemory_remember (overlay semantics, credential
     filter, dedup ladder all apply server-side).

Run (manual or via scheduled task):
  DEEPSEEK_API_KEY=sk-... python dream.py [--window 90] [--min-turns 6]
"""
import argparse
import hashlib
import json
import os
import re
import pathlib
import sys
import time
import urllib.request

# silent under pythonw (scheduled task): route prints to a log file.
# Text mode + line buffering -- the pythonw/buffering lesson from
# server.log (buffering=0 binary streams crash sys.stderr writes).
if sys.stdout is None or sys.stderr is None:
    _log = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "dream.log"), "a", buffering=1,
                encoding="utf-8")
    sys.stdout = sys.stderr = _log

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "flymemory"))

# scheduled-task context has no shell env: fall back to the verified
# key source (same file the run_*_with_key.py helpers use). Key stays
# out of the repo and out of logs.  NOTE: the sys.path inserts above
# must precede this block -- local_config lives next to dream.py.
if not os.environ.get("DEEPSEEK_API_KEY"):
    # key file path is machine-local (flymemory/local_config.py is
    # git-ignored); set DEEPSEEK_KEY_FILE or create local_config.py with
    # DEEPSEEK_KEY_FILE=<path> on your own machine.
    try:
        import re as _re
        try:
            from local_config import DEEPSEEK_KEY_FILE  # type: ignore
        except ImportError:
            DEEPSEEK_KEY_FILE = os.environ.get("DEEPSEEK_KEY_FILE", "")
        if DEEPSEEK_KEY_FILE and os.path.exists(DEEPSEEK_KEY_FILE):
            _src = open(DEEPSEEK_KEY_FILE, encoding="utf-8").read()
            _m = _re.search(r'api_key="([^"]+)"', _src)
            if _m:
                os.environ["DEEPSEEK_API_KEY"] = _m.group(1)
    except Exception:
        pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "flymemory"))

from bench_memory_judgment import ds_client, parse_decision  # noqa: E402
from bench_lme_e2e import ANSWER_SYSTEM, JUDGE_SYSTEM, MODEL  # noqa: E402

MCP_URL = "http://127.0.0.1:8765/mcp"

DISTILL_SYSTEM = """You are the memory-consolidation module of a personal AI
assistant. Given a recent conversation window, distill the DURABLE facts and
decisions worth keeping long-term: preferences, numbers, names, dates,
plans, outcomes, corrections. Write 1-6 short self-contained entries. Do NOT
invent anything not present in the conversation. Reply with ONLY a JSON
array of strings."""

MERGE_SYSTEM = """You decide whether two memory entries state the SAME fact.

Reply with ONLY this JSON:
{"same": true/false, "merged": "...", "why": "..."}

Rules:
- same=true ONLY when both describe the same subject and agree -- a rewording,
  a duplicate, or one strictly containing the other.
- If they disagree (different values, different dates, one replaces the other),
  set same=false. Do not reconcile a contradiction into one sentence.
- When same=true, "merged" is ONE self-contained sentence in the source language
  that keeps EVERY concrete detail from both (numbers, names, dates, paths).
  Never add anything that is not in the two entries.
- When same=false, "merged" is an empty string.
"""

REORG_SYSTEM = """You read a digest of an AI agent's long-term memory, one topic bucket at
a time, and look for what a per-session pass cannot see: facts that are actually the
same thing across entries, rules that keep being re-learned, and stale structures.

Reply with ONLY this JSON:
{"conclusions": ["..."], "redundant": [[id, id], ...], "stale": [id, ...]}

Rules:
- conclusions: at most 3 durable, reusable statements. Each must be supported by the
  entries shown. Skip anything that is only true for one session.
- redundant: id pairs that state the same fact. Only pairs whose ids are both shown.
- stale: ids that a newer entry in the digest clearly contradicts. Only ids shown.
- Empty lists are a good answer. Inventing structure is worse than reporting none.
- Write every conclusion in the language the entries use.
"""

CLUSTER_SYSTEM = """You are given several memory entries. Decide whether they ALL state
the same fact.

Reply with ONLY this JSON:
{"same": true/false, "merged": "...", "keep": [ids that differ], "why": "..."}

Rules:
- same=true ONLY if every entry describes the same subject and they agree.
- If one entry carries a different value, date, path or decision, set same=false and
  list that entry's id in "keep". Do not reconcile a disagreement into one sentence.
- When same=true, "merged" is ONE self-contained sentence in the source language that
  keeps EVERY concrete detail from every entry (numbers, names, dates, paths). Never
  add anything that is not in the given entries.
"""

AUDIT_SYSTEM = """You are a strict factuality judge. Given SOURCE TURNS and a
distilled MEMORY ENTRY, decide whether every claim in the entry is supported
by the source turns. Reply with ONLY:
{"supported": true/false, "unsupported_claims": ["..."]}"""


DREAM_BASE = os.environ.get("FLYMEMORY_DREAM_BASE_URL",
                            "https://developer.amd.com.cn/radeon/api/v1").rstrip("/")
DREAM_MODEL = os.environ.get("FLYMEMORY_DREAM_MODEL", "Qwen3.8-Flash-Next")
# Measured on that endpoint 2026-10-31: Qwen3.8-Flash-Next returns clean JSON in
# ~13s, GLM-5.3-Flash ~27s, Qwen3.8-27B intermittently empty, MiMo 61s,
# DeepSeek-V4.1-Flash 429 under load.
DREAM_FALLBACKS = ("GLM-5.3-Flash", "DeepSeek-V4-Flash")
_DREAM_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
             "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")


def _dream_key():
    return (os.environ.get("FLYMEMORY_DREAM_API_KEY")
            or os.environ.get("AMDRADEON_API_KEY") or "")


def _free_endpoint_chat(system, user, max_tokens):
    """One call to the free OpenAI-compatible endpoint; "" when unavailable."""
    key = _dream_key()
    if not key:
        return ""
    chain = [DREAM_MODEL] + [m for m in DREAM_FALLBACKS if m != DREAM_MODEL]
    for model_name in chain:
        body = json.dumps({"model": model_name,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}],
                           "temperature": 0, "max_tokens": max_tokens}).encode()
        req = urllib.request.Request(
            DREAM_BASE + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json",
                     "Authorization": "Bearer " + key, "User-Agent": _DREAM_UA})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                payload = json.loads(resp.read().decode())
            text = payload["choices"][0]["message"].get("content") or ""
            if text.strip():
                return text
        except Exception:
            continue
    return ""


def llm_chat(system, user, max_tokens=900, model=None):
    """Compatibility wrapper used by merge/cluster/components passes."""
    return _free_endpoint_chat(system, user, max_tokens)


def ds_chat(client, system, user, max_tokens=900):
    """Free endpoint when configured, otherwise the original DeepSeek client."""
    text = _free_endpoint_chat(system, user, max_tokens)
    if text:
        return text
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=0, max_tokens=max_tokens)
    return r.choices[0].message.content or ""


def mcp_call(*args, **kwargs):
    """Call a tool on the running flymemory service over streamable-http.

    Accepts (name, arguments) or (url, name, arguments) for compatibility with
    both the upstream call sites and the dsh passes.
    """
    if len(args) == 3:
        url, name, arguments = args
    elif len(args) == 2:
        url, (name, arguments) = MCP_URL, args
    else:
        raise TypeError("mcp_call expects (name, arguments) or (url, name, arguments)")
    url = url or MCP_URL
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": name, "arguments": arguments}})
    req = urllib.request.Request(
        url, data=body.encode(), method="POST",
        headers={"Content-Type": "application/json",
                 "Accept": "application/json, text/event-stream"})
    with urllib.request.urlopen(req, timeout=kwargs.get("timeout", 60)) as resp:
        payload = resp.read().decode("utf-8", "replace")
    for line in payload.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            payload = line[5:].strip()
            break
    try:
        d = json.loads(payload)
    except json.JSONDecodeError:
        return "mcp_error: unparseable response"
    result = d.get("result", {})
    content = result.get("content", [])
    return content[0].get("text", "") if content else json.dumps(result)[:200]

def parse_array(raw):
    """Extract a JSON string array from raw output, with truncation repair.

    Returns (list, error) -- error None on success.
    Progressive repair for truncated output: try the raw slice, then
    progressively shorter prefixes that end at a complete string element,
    each closed with ]."""
    start = raw.find("[")
    if start < 0:
        return None, "no JSON array in output"
    body = raw[start:]
    candidates = [body]
    q = body.rfind('"')
    while q > 0:
        candidates.append(body[:q + 1] + "]")
        q = body.rfind('"', 0, q)
    last_err = None
    for cand in candidates:
        try:
            arr = json.loads(cand)
            if isinstance(arr, list):
                return [str(x).strip() for x in arr if str(x).strip()], None
        except json.JSONDecodeError as e:
            last_err = f"@{e.pos}: {e.msg}"
    return None, last_err or "unparseable"


def distill(client, turns):
    convo = "\n".join(turns)[:8000]
    raw = ds_chat(client, DISTILL_SYSTEM, convo, max_tokens=900)
    entries, err = parse_array(raw)
    return entries or [], err


def audit_entry(client, source_turns, entry):
    src = "\n".join(source_turns)[:6000]
    d, err = parse_decision(ds_chat(
        client, AUDIT_SYSTEM,
        f"SOURCE TURNS:\n{src}\n\nENTRY:\n{entry}\n\nJudge now.",
        max_tokens=300))
    if err:
        return False, f"audit error: {err}"
    return bool(d.get("supported")), "; ".join(d.get("unsupported_claims", [])[:2])


_PROV_LITERAL_RES = (
    ("url", re.compile(r"https?://[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+")),
    ("path", re.compile(r"[A-Za-z]:\\[A-Za-z0-9_.\-\\]+|/(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+")),
    ("ip", re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")),
    ("version", re.compile(r"(?i)\bv\d+(?:\.\d+)+|\b\d+\.\d+\.\d+\b")),
    ("error", re.compile(r"(?i)\b(?:E|ERR|ERROR|HTTP)[-_ ]?\d{3,4}\b|\b0x[0-9a-f]+\b")),
)
_PORT_WORD_RE = re.compile(r"(?i)(?:port|端口)\s*[:：]?\s*(\d{2,5})\b")
_PORT_HOST_RE = re.compile(r"(?:[A-Za-z][A-Za-z0-9.-]*|\d{1,3}(?:\.\d{1,3}){3}):(\d{2,5})\b")
_CODE_RE = re.compile(r"`([^`]+)`")


def literal_provenance_tokens(text):
    """Hard literals that must be traceable to a source: URL/path/IP/port/version/code/error."""
    raw = text or ""
    out = []
    for kind, rx in _PROV_LITERAL_RES:
        for value in sorted(set(rx.findall(raw))):
            out.append((kind, value.rstrip(".,;:)]}")))
    for value in sorted(set(_PORT_WORD_RE.findall(raw)) | set(_PORT_HOST_RE.findall(raw))):
        out.append(("port", value))
    for value in sorted(set(_CODE_RE.findall(raw))):
        out.append(("code", value.strip()))
    # de-duplicate while preserving order
    seen = set(); result = []
    for item in out:
        if item[1] and item not in seen:
            seen.add(item); result.append(item)
    return result


def literal_provenance_missing(generated, sources):
    """Return hard literals in generated text absent from the cited source text(s)."""
    source_text = "\n".join(str(s or "") for s in sources).lower()
    missing = []
    for kind, value in literal_provenance_tokens(generated):
        if value.lower() not in source_text:
            missing.append(f"{kind}:{value}")
    return missing


def _certificate_tokens(text):
    """Protected facts in a merge: numbers, dates, URLs, paths, backticked spans."""
    raw = text or ""
    dates = set(re.findall(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", raw))
    urls = set(re.findall(r"https?://[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+", raw))
    paths = set(re.findall(r"[A-Za-z]:\\[A-Za-z0-9_.\-\\]+|/(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+", raw))
    codes = set(re.findall(r"`([^`]+)`", raw))
    numbers = set(re.findall(r"\d+(?:\.\d+)?", raw))
    return dates, urls, paths, codes, numbers


def merge_certificate(originals, merged, max_ratio=0.98):
    """Cheap preservation certificate for a model-written merge.

    A merge must not silently drop concrete facts: numbers, dates, URLs, paths and
    backticked identifiers from the originals have to survive in the merged text,
    and the merged text may not be longer than the originals combined (beyond a
    small connective allowance). Returns (ok, reason).
    """
    merged = (merged or "").strip()
    if not merged:
        return False, "empty merged text"
    texts = [t or "" for t in originals]
    dates, urls, paths, codes, numbers = set(), set(), set(), set(), set()
    for text in texts:
        d, u, p, c, n = _certificate_tokens(text)
        dates |= d; urls |= u; paths |= p; codes |= c; numbers |= n
    missing = []
    for group_name, group in (("date", dates), ("url", urls), ("path", paths),
                              ("code", codes), ("number", numbers)):
        for token in sorted(group):
            needle = token if group_name in ("url", "path", "code", "date") else token
            if needle not in merged:
                missing.append(f"{group_name}:{token}")
    if missing:
        return False, "missing " + ", ".join(missing[:4])
    source_len = sum(len(t) for t in texts)
    if source_len and len(merged) > max(source_len * max_ratio, source_len + 20):
        return False, f"merged too long ({len(merged)} > {source_len})"
    return True, "ok"




def merge_pass(url=None, limit=8, min_sim=0.80, apply=False, chat=None, pool=2000):
    """Ask the model which near-duplicate pairs are actually one fact.

    Mechanical organize can only retire exact copies and stale state keys. ``merge``
    covers the rest: the model reads both entries and either produces one sentence
    that keeps every detail, or says they differ (in which case nothing is touched).
    """
    call = chat or llm_chat
    # Rotate a persisted cursor so successive runs walk the WHOLE library: one
    # pass over 20k entries is an O(n^2) scan, a 2k window per run is cheap.
    cursor_path = pathlib.Path(os.environ.get("FLYMEMORY_MERGE_CURSOR",
                                              os.path.join(os.environ.get("TEMP", "."),
                                                           "flymemory-merge-cursor.json")))
    cursor = 0
    try:
        cursor = int(json.loads(cursor_path.read_text(encoding="utf-8")).get("offset", 0))
    except Exception:                        # noqa: BLE001 - first run
        cursor = 0
    raw = mcp_call(url, "flymemory_conflict_pairs",
                   {"min_sim": min_sim, "limit": max(1, int(limit)),
                    "pool_limit": max(100, int(pool)), "offset": cursor})
    if pool:
        try:
            cursor_path.parent.mkdir(parents=True, exist_ok=True)
            cursor_path.write_text(json.dumps({"offset": cursor + int(pool)}), encoding="utf-8")
        except Exception:                    # noqa: BLE001 - cursor is best effort
            pass
    try:
        pairs = json.loads(raw) if raw.strip().startswith("[") else []
    except json.JSONDecodeError:
        pairs = []
    if not pairs and raw.strip() and not raw.strip().startswith("["):
        print("merge: candidate query failed -> " + raw.strip()[:160], flush=True)
    if not pairs:
        print("merge: no candidate pairs", flush=True)
        return 0

    merged_count = 0
    for pair in pairs:
        if any(pair.get(t, "A") != "A" for t in ("a_trust", "b_trust")):
            print(f"  [skip-trust] #{pair['a_id']}~#{pair['b_id']} involves higher-trust memory", flush=True)
            continue
        prompt = "A:\n" + str(pair.get("a_text", "")) + "\n\nB:\n" + str(pair.get("b_text", ""))
        decision, error = parse_decision(call(MERGE_SYSTEM, prompt, max_tokens=400))
        if error:
            print(f"  [skip] #{pair['a_id']}~#{pair['b_id']} ({error})", flush=True)
            continue
        if not decision.get("same"):
            print(f"  [DIFFERENT] #{pair['a_id']} ~ #{pair['b_id']} "
                  f"sim={pair['sim']}: {decision.get('why', '')[:90]}", flush=True)
            continue
        merged_text = str(decision.get("merged") or "").strip()
        if not merged_text:
            print(f"  [skip] #{pair['a_id']}~#{pair['b_id']}: same but no merged text",
                  flush=True)
            continue
        ok_cert, why_cert = merge_certificate(
            [pair.get("a_text", ""), pair.get("b_text", "")], merged_text)
        if not ok_cert:
            print(f"  [REJECT-CERT] #{pair['a_id']}~#{pair['b_id']}: {why_cert}", flush=True)
            continue
        print(f"  [MERGE] #{pair['a_id']} + #{pair['b_id']} -> {merged_text[:90]}", flush=True)
        merged_count += 1
        if not apply:
            continue
        written = mcp_call(url, "flymemory_remember",
                           {"text": merged_text, "tags": "dream,merged", "source": "model",
                            "chunk": False})
        match = re.search(r"#(\d+)", str(written))
        if not match:
            print(f"    -> write failed: {str(written)[:80]}", flush=True)
            continue
        new_id = int(match.group(1))
        retired = 0
        for old_id in (pair["a_id"], pair["b_id"]):
            if int(old_id) == new_id:
                # The merged text deduped into one of the originals: that entry IS
                # the merge target now, so superseding it into itself is pointless.
                continue
            mcp_call(url, "flymemory_supersede",
                     {"old_memory_id": int(old_id), "new_memory_id": new_id})
            retired += 1
        where = "in place" if retired < 2 else "as a new entry"
        print(f"    -> merge landed {where} at #{new_id}, {retired} original(s) retired",
              flush=True)

    mode = "applied" if apply else "dry-run, nothing written"
    print(f"merge: {merged_count} pair(s) merged ({mode})", flush=True)
    return 0



def cluster_pass(url=None, limit=5, min_sim=0.82, apply=False, pool=4000):
    """Fold a whole group of synonyms into one entry with a single model call."""
    raw = mcp_call(url, "flymemory_clusters",
                   {"min_sim": min_sim, "limit": max(1, int(limit)),
                    "min_size": 3, "max_size": 8, "pool_limit": max(1, int(pool))})
    try:
        clusters = json.loads(raw) if raw.strip().startswith("[") else []
    except json.JSONDecodeError:
        clusters = []
    if not clusters and raw.strip() and not raw.strip().startswith("["):
        print("cluster: query failed -> " + raw.strip()[:160], flush=True)
    if not clusters:
        print("cluster: no groups of 3+ found", flush=True)
        return 0

    merged_count = 0
    for group in clusters:
        ids = group.get("ids") or []
        texts = group.get("texts") or []
        if len(ids) < 3:
            continue
        if any(x != "A" for x in (group.get("trusts") or [])):
            print("  [skip-trust] cluster %s involves higher-trust memory" % (ids,), flush=True)
            continue
        numbered = "\n".join("[%s] %s" % (i, t) for i, t in zip(ids, texts))
        answer = llm_chat(CLUSTER_SYSTEM, "ENTRIES:\n" + numbered, max_tokens=600)
        if not (answer or "").strip():
            print("  [skip] cluster %s (no model reply)" % (ids,), flush=True)
            continue
        parsed, parse_error = parse_decision(answer)
        if parse_error:
            print("  [skip] cluster %s (%s)" % (ids, parse_error), flush=True)
            continue
        if not parsed.get("same"):
            keep = ", ".join("#%s" % i for i in parsed.get("keep", [])[:4])
            print("  [DIFFERENT] %d entries, kept: %s -- %s"
                  % (len(ids), keep or "n/a", str(parsed.get("why", ""))[:80]), flush=True)
            continue
        merged_text = str(parsed.get("merged") or "").strip()
        if not merged_text:
            print("  [skip] cluster %s: same but no merged text" % (ids,), flush=True)
            continue
        ok_cert, why_cert = merge_certificate(texts, merged_text)
        if not ok_cert:
            print("  [REJECT-CERT] cluster %s: %s" % (ids, why_cert), flush=True)
            continue
        print("  [CLUSTER %d] %s -> %s" % (len(ids),
              ", ".join("#%s" % i for i in ids), merged_text[:80]), flush=True)
        merged_count += 1
        if not apply:
            continue
        written = mcp_call(url, "flymemory_remember",
                           {"text": merged_text, "tags": "dream,merged,cluster",
                            "source": "model", "chunk": False})
        match = re.search(r"#(\d+)", str(written))
        if not match:
            print("    -> write failed: %s" % str(written)[:80], flush=True)
            continue
        new_id = int(match.group(1))
        retired = 0
        for old_id in ids:
            if int(old_id) == new_id:
                continue
            mcp_call(url, "flymemory_supersede",
                     {"old_memory_id": int(old_id), "new_memory_id": new_id})
            retired += 1
        print("    -> #%d consolidated, %d original(s) retired" % (new_id, retired),
              flush=True)

    mode = "applied" if apply else "dry-run, nothing written"
    print("cluster: %d group(s) consolidated (%s)" % (merged_count, mode), flush=True)
    return 0


REORG_PROMPT = """Topic bucket: %s (%d entries total, these are the most used/recent)

%s
"""


def reorganize_pass(url=None, apply=False, buckets=8, per_bucket=12,
                    recent_days=0.0):
    """The daily pass: mechanical cleanup, then one macro reading of the library.

    Claude's dreams rewrite the whole store; this does the part that is safe to
    automate daily -- retire what is structurally stale, then read a bounded digest
    with the model and write ONE playbook entry (yesterday's is superseded), so the
    macro view never contradicts the evidence entries it came from.
    """
    print("reorganize: mechanical pass", flush=True)
    print("  " + mcp_call(url, "flymemory_organize", {"apply": True}).replace("\n", "\n  "),
          flush=True)

    raw = mcp_call(url, "flymemory_digest",
                   {"buckets": max(1, int(buckets)), "per_bucket": max(1, int(per_bucket)),
                    "recent_days": float(recent_days)})
    try:
        digest = json.loads(raw) if raw.strip().startswith("[") else []
    except json.JSONDecodeError:
        digest = []
    if not digest:
        print("reorganize: empty digest -> nothing to do", flush=True)
        return 0

    conclusions, redundant, stale = [], [], []
    for group in digest:
        lines = "\n".join("[%s | %s | used %dx] %s"
                          % (item["id"], item["date"], item["uses"], item["text"])
                          for item in group.get("entries", []))
        answer = llm_chat(REORG_SYSTEM, REORG_PROMPT % (group.get("bucket"), group.get("total"), lines),
                          max_tokens=800)
        parsed, error = parse_decision(answer or "")
        if error:
            print(f"  [{group.get('bucket')}] skipped ({error})", flush=True)
            continue
        got = parsed.get("conclusions") or []
        conclusions.extend(str(c) for c in got[:3])
        redundant.extend(parsed.get("redundant") or [])
        stale.extend(parsed.get("stale") or [])
        print(f"  [{group.get('bucket')}] {len(got)} conclusion(s), "
              f"{len(parsed.get('redundant') or [])} redundant pair(s)", flush=True)

    if not conclusions:
        print("reorganize: no conclusion survived review", flush=True)
        return 0

    body = ("每日重排（%s）\n\n" % time.strftime("%Y-%m-%d")
            + "\n".join("* " + c for c in conclusions[:10]))
    print("\nplaybook:", flush=True)
    for c in conclusions[:6]:
        print("  * " + c[:100], flush=True)
    if redundant:
        print(f"  redundant pairs reported: {len(redundant)}", flush=True)
    if stale:
        print(f"  stale ids reported: {len(stale)}", flush=True)

    if not apply:
        print("reorganize: dry-run, nothing written", flush=True)
        return 0

    previous = mcp_call(url, "flymemory_recall",
                        {"query": "每日重排 playbook 宏观结论", "top_k": 5})
    previous_ids = [int(m) for m in re.findall(r"#(\d+)", str(previous))]
    written = mcp_call(url, "flymemory_remember",
                       {"text": body, "tags": "playbook,daily", "source": "model",
                        "chunk": False})
    match = re.search(r"#(\d+)", str(written))
    if not match:
        print("  playbook write failed: " + str(written)[:100], flush=True)
        return 1
    new_id = int(match.group(1))
    retired = 0
    for old_id in previous_ids:
        if old_id == new_id:
            continue
        result = mcp_call(url, "flymemory_supersede",
                          {"old_memory_id": old_id, "new_memory_id": new_id})
        if "SUPERSEDED" in str(result).upper() or "superseded" in str(result):
            retired += 1
    print(f"  playbook stored as #{new_id}, {retired} older playbook(s) retired", flush=True)
    return 0


COMPONENTS_SYSTEM = """You extract atomic, reusable memory components from a topic bucket
of an AI agent's long-term memory. Return ONLY JSON:
{"components": [{"text": "...", "evidence_ids": [12, 34], "kind": "fact|constraint|update|attribute|relation|event"}]}
Rules:
- A component is ONE self-contained fact, preference, constraint, or update.
- Cite at least one evidence id that is shown in the bucket; never invent ids.
- Keep concrete numbers, dates, names, paths and decisions verbatim from the evidence.
- Extract 0-4 components; skip small talk, questions without answers, and duplicates.
- Write in the language of the entries.
"""


def components_pass(url, db_path=None, apply=False, buckets=6, per_bucket=8,
                    per_entry_chars=400, target_path=""):
    """Offline xMemory-style derivative: components + topic groups, linked to raw ids.

    This never edits the memory library; it writes a sidecar JSON next to it. The
    raw store stays the source of truth and rcb can rebuild this from scratch.
    """
    raw = mcp_call(url, "flymemory_digest", {
        "buckets": int(buckets), "per_bucket": int(per_bucket),
        "recent_days": 0.0, "per_entry_chars": int(per_entry_chars)})
    try:
        digest = json.loads(raw) if raw.strip().startswith("[") else []
    except json.JSONDecodeError:
        digest = []
    if not digest:
        print("components: empty digest", flush=True)
        return 0
    available = set()
    source_texts = {}
    for bucket in digest:
        for e in bucket.get("entries", []):
            try:
                mid = int(e.get("id"))
                available.add(mid)
                source_texts[mid] = str(e.get("text") or "")
            except (TypeError, ValueError):
                pass
    merged = {}
    for bucket in digest:
        name = str(bucket.get("bucket") or "other")
        entries = bucket.get("entries") or []
        if not entries:
            continue
        lines = []
        for e in entries:
            text = str(e.get("text") or "").replace("\n", " ")[:max(40, int(per_entry_chars))]
            lines.append("[%s] %s" % (e.get("id"), text))
        prompt = "Topic bucket: %s\n\nEntries:\n%s\n\nExtract components now." % (
            name, "\n".join(lines))
        answer = llm_chat(COMPONENTS_SYSTEM, prompt, max_tokens=1200) or ""
        parsed, err = parse_decision(answer)
        if err:
            print("  [skip] bucket %s (%s)" % (name, err), flush=True)
            continue
        comps = parsed.get("components") or []
        if not isinstance(comps, list):
            continue
        for comp in comps:
            if not isinstance(comp, dict):
                continue
            text = str(comp.get("text") or "").strip()
            if not text:
                continue
            ids = []
            for x in (comp.get("evidence_ids") or []):
                try:
                    i = int(x)
                except (TypeError, ValueError):
                    continue
                if i in available:
                    ids.append(i)
            if not ids:
                print("  [skip] no valid evidence: " + text[:60], flush=True)
                continue
            missing = literal_provenance_missing(
                text, [source_texts.get(i, "") for i in ids])
            if missing:
                print("  [skip-provenance] " + text[:60] + " (" + ", ".join(missing[:3]) + ")",
                      flush=True)
                continue
            kind = str(comp.get("kind") or "fact").strip()[:24] or "fact"
            key = re.sub(r"\s+", " ", text).strip().lower()
            if key in merged:
                old = merged[key]
                old["evidence_ids"] = sorted(set(old["evidence_ids"]) | set(ids))
            else:
                merged[key] = {"text": text, "evidence_ids": sorted(set(ids)),
                               "group": name, "kind": kind}
    components = list(merged.values())
    groups = sorted({c["group"] for c in components})
    print("components: %d components from %d bucket(s), %d group(s)" % (
        len(components), len(digest), len(groups)), flush=True)
    if not components:
        return 0
    if not apply:
        for c in components[:5]:
            print("  [%s] %s  <- %s" % (
                c["group"], c["text"][:100],
                ",".join("#%d" % i for i in c["evidence_ids"])), flush=True)
        print("components: dry-run, nothing written", flush=True)
        return 0
    from flymemory.v3 import _embed
    for c in components:
        try:
            c["embedding"] = [round(float(x), 6) for x in _embed(c["text"]).tolist()]
        except Exception as e:
            c["embedding"] = None
            print("  [warn] embed failed: %s" % e, flush=True)
    path = target_path or (os.path.splitext(os.path.abspath(db_path))[0] + ".components.json"
                           if db_path else "")
    if not path:
        print("components: no --db / --components-path", flush=True)
        return 1
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    data = {"version": 1, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "library": os.path.abspath(db_path) if db_path else "",
            "source_entries": len(available), "groups": groups,
            "components": components}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    os.replace(tmp, path)
    print("components: wrote %s (%d components)" % (path, len(components)), flush=True)
    return 0


def main():
    from flymemory.v3 import load  # read-only pkl access for the window

    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=90,
                    help="RECENT window in minutes (default 90)")
    ap.add_argument("--min-turns", type=int, default=6,
                    help="skip if fewer than this many turns in window")
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be stored, write nothing")
    ap.add_argument("--shadow", action="store_true",
                    help="write proposals to a JSON file instead of the store")
    ap.add_argument("--promote", default="",
                    help="write the proposals saved by an earlier --shadow run")
    ap.add_argument("--shadow-dir", default="",
                    help="where --shadow writes (default: next to this file)")
    ap.add_argument("--compartment", default="",
                    help="dream only entries tagged comp:<name> (default: "
                         "ungrouped entries without any comp: tag). Use "
                         "'all' to dream everything together")
    ap.add_argument("--components", action="store_true",
                    help="extract derived components/groups from the digest (dry-run)")
    ap.add_argument("--components-apply", action="store_true",
                    help="write the derived components sidecar next to the library")
    ap.add_argument("--components-buckets", type=int, default=6)
    ap.add_argument("--components-per-bucket", type=int, default=8)
    ap.add_argument("--components-per-entry-chars", type=int, default=400)
    ap.add_argument("--components-path", default="")
    ap.add_argument("--merge", action="store_true",
                    help="ask the model which near-duplicate pairs are one fact")
    ap.add_argument("--merge-apply", action="store_true")
    ap.add_argument("--merge-limit", type=int, default=8)
    ap.add_argument("--merge-min-sim", type=float, default=0.80)
    ap.add_argument("--merge-pool", type=int, default=2000)
    ap.add_argument("--cluster", action="store_true")
    ap.add_argument("--cluster-apply", action="store_true")
    ap.add_argument("--cluster-limit", type=int, default=5)
    ap.add_argument("--cluster-min-sim", type=float, default=0.82)
    ap.add_argument("--cluster-pool", type=int, default=4000)
    ap.add_argument("--reorganize", action="store_true")
    ap.add_argument("--reorganize-apply", action="store_true")
    ap.add_argument("--reorg-buckets", type=int, default=8)
    ap.add_argument("--reorg-per-bucket", type=int, default=12)
    ap.add_argument("--reorg-days", type=float, default=0.0)
    ap.add_argument("--organize", action="store_true")
    ap.add_argument("--organize-apply", action="store_true")
    args = ap.parse_args()

    if args.reorganize or args.reorganize_apply:
        return reorganize_pass(None, args.reorganize_apply,
                                args.reorg_buckets, args.reorg_per_bucket,
                                args.reorg_days)

    if args.cluster:
        return cluster_pass(None, args.cluster_limit,
                            args.cluster_min_sim, args.cluster_apply,
                            pool=args.cluster_pool)

    if args.merge:
        return merge_pass(None, args.merge_limit, args.merge_min_sim,
                          args.merge_apply, pool=args.merge_pool)

    if args.organize or args.organize_apply:
        print(mcp_call("flymemory_organize",
                       {"apply": bool(args.organize_apply)}), flush=True)
        print(flush=True)
    if args.components or args.components_apply:
        pkl = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "flymemory", "flymemory_v3.pkl")
        return components_pass(None, pkl, args.components_apply,
                               args.components_buckets, args.components_per_bucket,
                               args.components_per_entry_chars, args.components_path)

    here = os.path.dirname(os.path.abspath(__file__))
    # the RUNNING service owns flymemory/flymemory_v3.pkl; we only READ it
    # here (window snapshot) -- all writes go through MCP flymemory_remember
    pkl = os.path.join(here, "flymemory", "flymemory_v3.pkl")
    if not os.path.exists(pkl):
        sys.exit(f"memory store not found: {pkl}")
    mem = load(pkl, enable_hopfield=False)
    now = time.time()
    window_start = now - args.window * 60

    recent = [m for m in mem.memories
              if m.timestamp >= window_start and m.superseded_by is None]
    comp_tag = f"comp:{args.compartment}" if args.compartment and args.compartment != "all" else None
    if comp_tag:
        # compartment-scoped dreaming: exclude entries from OTHER
        # compartments (cross-domain contamination fix, 2026-09-26);
        # ungrouped entries (no comp: tag) stay included
        recent = [m for m in recent
                  if not any(t.startswith("comp:") and t != comp_tag
                             for t in m.tags)]
    if len(recent) < args.min_turns:
        print(f"dream: only {len(recent)} turns in the last {args.window}min "
              f"(min {args.min_turns}) -- skipping", flush=True)
        return
    recent.sort(key=lambda m: m.timestamp)
    turns = [f"{m.source}: {m.text}" for m in recent]
    span_new = (now - recent[0].timestamp) / 60
    print(f"dream: window has {len(recent)} turns ({span_new:.0f} min ago .. now)"
          + (f" [compartment={args.compartment}]" if args.compartment else ""),
          flush=True)

    client = ds_client()
    entries, derr = distill(client, turns)
    if derr:
        print(f"  [distill error] {derr}", flush=True)
    if not entries:
        print("dream: distillation produced nothing -- skipping", flush=True)
        return

    if args.promote:
        return promote(args)

    stored = []
    proposals = []
    for entry in entries:
        supported, note = audit_entry(client, turns, entry)
        print(f"  [{'KEEP' if supported else 'DROP'}] {entry[:80]}"
              + (f"  ({note})" if not supported else ""), flush=True)
        if not supported:
            continue
        missing = literal_provenance_missing(entry, turns)
        if missing:
            print("  [DROP-PROVENANCE] " + entry[:80] + " (" + ", ".join(missing[:4]) + ")",
                  flush=True)
            continue
        if args.dry_run:
            stored.append(entry)
            continue
        if args.shadow:
            proposals.append(entry)
            stored.append(entry)
            continue
        write_args = {"text": entry}
        if args.compartment and args.compartment != "all":
            write_args["compartment"] = args.compartment
        result = mcp_call("flymemory_remember", write_args)
        print(f"    -> {result[:100]}", flush=True)
        stored.append(entry)
    if args.shadow and proposals:
        directory = pathlib.Path(args.shadow_dir) if args.shadow_dir else pathlib.Path(
            os.path.dirname(os.path.abspath(__file__)))
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / ("dream-shadow-" + time.strftime("%Y%m%d-%H%M%S") + ".json")
        target.write_text(json.dumps({
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "window_minutes": args.window,
            "compartment": args.compartment,
            "proposals": proposals,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"dream: {len(proposals)} proposals written to {target}", flush=True)
        print("       review, then: python dream.py --promote " + str(target), flush=True)
        return

    mode = "(dry-run, not stored)" if args.dry_run else "stored via MCP"
    print(f"dream: {len(stored)} entries {mode}", flush=True)


def promote(args):
    """Write the proposals a --shadow run left on disk."""
    path = pathlib.Path(args.promote)
    if not path.exists():
        print(f"dream: proposal file not found: {path}", flush=True)
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    written = 0
    for entry in data.get("proposals", []):
        write_args = {"text": entry}
        compartment = data.get("compartment") or args.compartment
        if compartment and compartment != "all":
            write_args["compartment"] = compartment
        result = mcp_call("flymemory_remember", write_args)
        written += 1
        print(f"  -> {result[:100]}", flush=True)
    print(f"dream: promoted {written} entries from {path.name}", flush=True)


if __name__ == "__main__":
    main()
