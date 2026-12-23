"""FlyMemory v3.x — chunked semantic+lexical memory with decay and model-driven supersede.

Production recall path:
  text → multilingual MiniLM embedding → per-sentence chunks →
  vectorized cosine (max over query chunks) × power-law decay
  + lexical (IDF) boost for exact identifiers → top-k

Memory management:
  - auto-dedup with length-tiered thresholds (strengthen / merge / new)
  - supersede: the calling model marks stale states; superseded entries leave
    the default recall but stay queryable (include_superseded=True)
  - source provenance: "hook" (mechanical capture, unjudged) /
    "model" (model judged worth storing) / "import" (seed import)

Experimental (see bench_hopfield.py — keep or delete based on measurement):
  4096-d sparse binary codes + Hopfield matrix W for associative expansion.

Decay note: retention R(t) = (1 + t/tau)^-0.5 (power law, heavy tail).
This is NOT an exponential half-life: R(tau) = 1/sqrt(2) ≈ 0.707 and the
true half-life (R = 0.5) is 3*tau. The parameter is therefore named decay_tau.
"""

import numpy as np
import re
import math
import time
import os
import sys
import pickle
from collections import Counter, defaultdict
from typing import List, Tuple, Optional, Dict, Iterable, Set
from dataclasses import dataclass, field

# ===== Lazy model loading =====
_model = None

def _model_name() -> str:
    return os.environ.get("FLYMEMORY_MODEL",
                          "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        # Default to CPU: MiniLM encodes one sentence in ~10-30ms on CPU, while the
        # GPU is often saturated by training / ComfyUI (queueing there caused 120s
        # tool timeouts, measured 2026-09-18). Set FLYMEMORY_DEVICE=cuda to override.
        device = os.environ.get("FLYMEMORY_DEVICE", "cpu")
        # Multilingual embedder: all-MiniLM-L6-v2 is near-noise on Chinese
        # (structure-parallel unrelated sentences scored 0.983, truly related 0.50),
        # which was the root cause of "stale memory confusion" reports. L12-v2 covers
        # 50+ languages and is also 384-dim (same projection matrix). Switching the
        # model requires re-embedding the whole library. Override: FLYMEMORY_MODEL.
        _model = SentenceTransformer(_model_name(), device=device)
    return _model


def _embed(text: str) -> np.ndarray:
    return _get_model().encode(text, convert_to_numpy=True).astype(np.float32)


# Lexical-channel weight: exact identifier matches (part numbers, paths, IDs)
# must be able to outrank mere semantic similarity. 0.25 keeps semantic ranking
# primary while letting a rare-token exact match win. See bench_recall_speed.py.
LEX_WEIGHT = 0.25

# Source weight = cheap importance proxy (the "importance" dimension without a
# judge model): model-precision-stored and curated-import entries were judged
# worth keeping by the calling agent; hook captures are unjudged transcript —
# including self-referential complaints that would otherwise outrank the very
# content they complain about (measured 2026-09-20: hook echo 0.719 beat the
# novel-progress entry at 0.71 on the same topic).
SOURCE_WEIGHT = {"model": 1.15, "import": 1.15, "model-supersede": 1.15,
                 "hook": 0.9, "auto": 1.0}


def _tokenize(text: str) -> Set[str]:
    """ASCII word tokens (len>=2, lowercased) + CJK character bigrams."""
    tokens: Set[str] = set()
    for w in re.findall(r"[a-zA-Z0-9_]+", text.lower()):
        if len(w) >= 2:
            tokens.add(w)
    chars = text
    for i in range(len(chars) - 1):
        a, b = chars[i], chars[i + 1]
        if "\u4e00" <= a <= "\u9fff" and "\u4e00" <= b <= "\u9fff":
            tokens.add(a + b)
    return tokens


def _is_junk_chunk(text: str) -> bool:
    """Reject chunks that are mostly symbols/table-borders/markdown debris.

    ASCII-art lines ("┌────┐", "│ ● │") and markdown leftovers ("---", "**x**")
    embed into vectors that spuriously match unrelated queries (measured 0.65
    cosine against a Chinese prose query, 2026-09-20) and outrank real content
    via lexical ties. Contentful = letters / digits / CJK.
    """
    if not text:
        return True
    contentful = sum(1 for ch in text if ch.isascii() and ch.isalnum()
                     or "\u4e00" <= ch <= "\u9fff")
    return contentful / len(text) < 0.45 or contentful < 4


# ===== Memory Entry =====
def _norm_state_key(k):
    """Canonical form of an entity-state key (v4 fix, ported from the
    dsh plugin fork 2026-10-29, measured there first).

    Without it, 'user.phone', 'User.Phone' and 'user.phone ' are three
    DIFFERENT state_keys: the I1 active-unique rule never fires across
    them, three "current" states coexist, and state_lookup returns
    whichever was written first -- silently stale (reproduced on the
    main repo the same day). Normalisation is strip + casefold
    (Unicode-aware; .lower() is not full case folding). Callers still
    own the namespacing convention."""
    if not isinstance(k, str):
        return None
    k = k.strip()
    return k.casefold() if k else None


@dataclass
class MemoryEntry:
    text: str
    response: str
    embedding: np.ndarray          # 384-dim multilingual embedding
    timestamp: float               # creation time (v4: created_at)
    last_accessed: float           # last recall time
    access_count: int              # how many times recalled
    tags: list
    memory_id: int
    superseded_by: Optional[int] = None   # replaced by a newer entry; excluded from default recall
    source: str = "hook"                  # hook=mechanical capture / model=model-judged / import / auto
    evidence_ids: List[int] = field(default_factory=list)  # for consolidated entries: the raw entries kept as evidence
    # --- v4 Temporal-Evidence fields (v4-rfc.md §3.1; additive, default None) ---
    updated_at: Optional[float] = None    # last text-changing edit (rewriting merge)
    valid_from: Optional[float] = None    # state starts being true (defaults to timestamp)
    valid_to: Optional[float] = None      # state stops being true (set on supersede; None = current)
    state_key: Optional[str] = None       # entity-state lookup key, e.g. "user.phone"
    state_value: Optional[str] = None     # current value for the state_key


# ===== Chunking: one block per sentence so multi-topic messages stay separable =====
def split_chunks(text: str, min_len: int = 10, max_len: int = 120) -> List[str]:
    """Split at sentence terminators; one sentence per chunk; over-long sentences
    split at commas; a short fragment merges into the previous chunk ONLY when
    that chunk does not end with sentence-final punctuation (i.e. they are parts
    of the same sentence). A short but complete sentence ("好。") stands alone.

    Do NOT buffer multiple sentences into one chunk: Chinese is dense and two
    sentences are usually two topics — buffering up to max_len made short
    messages un-splittable (measured 2026-09-19).
    """
    chunks: List[str] = []
    # Protect thousands separators ("1,800", "10,000") from the comma split below:
    # splitting "1," / "800" destroyed numeric facts and corrupted arithmetic.
    _THOU = "\x00"
    for p in (p.strip() for p in re.split(r"(?<=[。！？；!?\n])\s*", text) if p.strip()):
        if len(p) > max_len:
            b = ""
            p = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", _THOU, p)
            for s in re.split(r"(?<=[，,、：:])\s*", p):
                if b and len(b) + len(s) > max_len:
                    chunks.append(b)
                    b = s
                else:
                    b = f"{b}{s}" if b else s
            if b:
                chunks.append(b)
        else:
            chunks.append(p)

    def _ends_sentence(s: str) -> bool:
        return bool(s) and s[-1] in "。！？；!?…"

    merged: List[str] = []
    for c in chunks:
        if merged and len(c) < min_len and not _ends_sentence(merged[-1]):
            merged[-1] = f"{merged[-1]}{c}"
        else:
            merged.append(c)
    return [c.strip().replace(_THOU, ",") for c in merged if c.strip()]


_CRED_PATTERNS = ("ghp_", "github_pat_", "pypi-AgEI", "sk-ant-", "sk-proj-",
                  "AKIA", "-----BEGIN", "xoxb-", "xoxp-",
    "npm_",
    "hf_",
    "AIza",
    "glpat-",
    "gho_",
    "xoxa-",
    "sk_live_",
)


# Prefix families that cannot be matched as plain substrings without false
# positives ("src-" contains "rc-"). Two free-endpoint keys reached the live store
# on 2026-10-31 before these existed.
_CRED_REGEX = (
    re.compile(r"rc-[0-9a-f]{32,}"),            # AMD Radeon free endpoint
    re.compile(r"user_[A-Za-z0-9]{32,}"),        # Command Code gateway
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),        # DeepSeek-style
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),         # Groq
    re.compile(r"\b[A-Za-z0-9_-]{40,}\b(?=.*(?:key|token|secret))", re.I),
)


def _contains_credential(text: str) -> bool:
    """Server-side sanitizer: applies to EVERY write path (hook, model, import),
    not just the hook -- the hook filter alone is a single point of trust."""
    if any(p in text for p in _CRED_PATTERNS):
        return True
    return any(rx.search(text) for rx in _CRED_REGEX)


# merge provenance rule: a restatement must never demote the provenance of the
# entry it merges into (a hook retelling of a model-judged conclusion stays
# "model" -- SOURCE_WEIGHT depends on it)
_SOURCE_RANK = {"auto": 0, "hook": 1, "import": 2, "model": 3}

# MemKernel-inspired trust ring: U (user-asserted) > T (tool/auto/import) > A (assistant/model).
# Source is the only actor label available in this local engine, so it is the default mapping;
# explicit `trust` on an entry overrides it when present.
_TRUST_RANK = {"A": 0, "T": 1, "U": 2}


def trust_of_source(source: str) -> str:
    if source == "hook":
        return "U"
    if source in ("auto", "import"):
        return "T"
    return "A"


def trust_of_entry(entry) -> str:
    explicit = getattr(entry, "trust", None)
    if explicit in _TRUST_RANK:
        return explicit
    return trust_of_source(getattr(entry, "source", "model"))


def _trust_rank_source(source: str) -> int:
    return _TRUST_RANK[trust_of_source(source)]


def _trust_rank_entry(entry) -> int:
    return _TRUST_RANK[trust_of_entry(entry)]


# ===== SmartMemory =====
class SmartMemory:
    """Semantic+lexical associative memory with Ebbinghaus-style decay.

    Power-law decay R(t) = (1 + t/tau)^-0.5 modulated by rehearsal:
    R is ~0.707 at t=tau and 0.5 at t=3*tau (the true half-life).
    """

    def __init__(self, n_bits: int = 4096, sparsity: float = 0.05,
                 decay_tau: float = 2592000.0,          # 30 days: long-lived reference knowledge
                 decay_half_life: Optional[float] = None,  # legacy kwarg alias for decay_tau
                 enable_hopfield: bool = False,
                 two_stage: bool = False,
                 hamming_candidates: int = 100,
                 code_keep: float = 0.5,
                 enable_rerank: bool = False,
                 rerank_pool: int = 10,
                 rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """enable_hopfield=False by DEFAULT: bench_hopfield.py measured the
        associative expansion HURTING retrieval (Recall@5 0.189 → 0.043 on a
        1370-entry library — the 4096-bit W matrix is saturated far beyond its
        capacity, so crosstalk dominates). The 64 MiB matrix, per-store outer
        product and load-time rebuild are only paid when explicitly enabled.

        two_stage: Hamming prefilter (packed sparse codes) + dense rerank.
        OFF by default — see README "Two-stage retrieval" for the usage
        preconditions. Enable only for large libraries (N >= ~5000).

        enable_rerank: cross-encoder reranks the fused top-rerank_pool before
        returning top_k. OFF by default: costs one CE pass (~0.2-0.4s CPU per
        call) per recall. Measured on LongMemEval-oracle (500 questions,
        9.7k entries): see README "Cross-encoder rerank"."""
        if decay_half_life is not None:
            decay_tau = decay_half_life
        self.n_bits = n_bits
        self.sparsity = sparsity
        self.k_keep = max(int(n_bits * sparsity), 1)
        rng = np.random.default_rng(42)
        self.proj = rng.standard_normal((n_bits, 384)).astype(np.float32) / np.sqrt(384)
        self.enable_hopfield = enable_hopfield
        self.W = np.zeros((n_bits, n_bits), dtype=np.float32) if enable_hopfield else None
        self.two_stage = two_stage
        self.hamming_candidates = max(int(hamming_candidates), 1)
        self.enable_rerank = enable_rerank
        self.rerank_pool = max(int(rerank_pool), 1)
        self.rerank_model = rerank_model
        self._reranker = None
        # keep fraction for the PREFILTER binary codes. Measured sweep
        # (bench_prefilter_sweep.py, N=1370, C=100): fidelity@C 0.691 @5%,
        # 0.849 @25%, 0.861 @50% -- the biology-derived 5% is too sparse for
        # retrieval prefiltering (FlyPoet's U-curve transfers here).
        self.code_keep = float(code_keep)
        self.memories: List[MemoryEntry] = []
        self._next_id = 0
        self.decay_tau = float(decay_tau)
        # vectorized-recall cache
        self._mat: Optional[np.ndarray] = None
        self._mat_dirty = True
        self._codes_dirty = True
        # packed-code cache for the Hamming prefilter (built lazily)
        self._codes: Optional[np.ndarray] = None
        self._codes_dirty = True
        # lexical inverted index: token -> {memory_id}, df: token -> doc count
        self._lex_index: Dict[str, Set[int]] = defaultdict(set)
        self._df: Counter = Counter()
        self._entry_tokens: Dict[int, Set[str]] = {}

    # ----- encoding -----
    def _binary_from_emb(self, emb: np.ndarray) -> np.ndarray:
        code = self.proj @ emb
        k = min(self.k_keep, len(code))
        thresh = np.partition(code, -k)[-k]
        return np.where(code >= thresh, 1.0, -1.0)

    def _encode(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        emb = _embed(text)
        return self._binary_from_emb(emb), emb

    def _semantic_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        norm1 = np.linalg.norm(emb1) + 1e-8
        norm2 = np.linalg.norm(emb2) + 1e-8
        return float(max(0.0, np.dot(emb1, emb2) / (norm1 * norm2)))

    def _decay_tau_for(self, mem: MemoryEntry) -> float:
        """Dopamine-gated decay (the DA-neuron analogy): model-stored entries
        were JUDGED worth keeping, so their effective tau doubles. Unjudged
        hook chatter decays at the base rate."""
        return self.decay_tau * (2.0 if mem.source == "model" else 1.0)

    def _decay_weight(self, mem: MemoryEntry) -> float:
        dt = time.time() - mem.last_accessed
        tau = self._decay_tau_for(mem)
        base = (1.0 + dt / tau) ** (-0.5)
        rehearsal = 1.0 + 0.5 * np.log2(1 + mem.access_count)
        return min(base * rehearsal, 1.0)

    # ----- Hopfield (experimental; bench_hopfield.py decides keep/delete) -----
    def _hopfield_store(self, binary: np.ndarray):
        if self.W is not None:
            self.W += np.outer(binary, binary)

    def _hopfield_recall(self, binary: np.ndarray, max_iter: int = 10) -> np.ndarray:
        s = binary.copy()
        for _ in range(max_iter):
            new_s = np.sign(self.W @ s)
            new_s[new_s == 0] = 1
            if np.array_equal(new_s, s):
                break
            s = new_s
        return s

    def associate(self, memory: MemoryEntry, top_k: int = 5, hops: int = 2) -> List[Tuple[MemoryEntry, float]]:
        """Associative expansion: from a retrieved entry, evolve its sparse code on W
        and rank other entries by code overlap — surfaces entries *related* to the
        cue (co-stored context) rather than semantically *similar* ones.
        Only meaningful when enable_hopfield=True."""
        if self.W is None:
            return []
        s = self._binary_from_emb(memory.embedding)
        for _ in range(hops):
            s = np.sign(self.W @ s)
            s[s == 0] = 1
        scored = []
        for m in self.memories:
            if m.memory_id == memory.memory_id or m.superseded_by is not None:
                continue
            overlap = float(self._binary_from_emb(m.embedding) @ s) / self.k_keep
            if overlap > 0:
                scored.append((m, overlap))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]

    # ----- packed-code cache (Hamming prefilter) -----
    _popcount = getattr(np, "bitwise_count", None)

    def _pack_bits(self, bits: np.ndarray) -> np.ndarray:
        return np.packbits(bits.astype(np.uint8), axis=-1)

    def _query_code(self, q_embs: List[np.ndarray]) -> np.ndarray:
        """Query binary code: per-chunk k-WTA code, OR-unioned over chunks
        (a prefilter must widen, not narrow). Returns packed (n_bytes,) uint8."""
        union = np.zeros(self.n_bits, dtype=bool)
        for qe in q_embs:
            code = self.proj @ qe
            k = max(min(int(self.n_bits * self.code_keep), len(code)), 1)
            thresh = np.partition(code, -k)[-k]
            union |= code >= thresh
        return np.packbits(union.astype(np.uint8))

    def _packed_code_matrix(self) -> np.ndarray:
        """(N, n_bits/8) uint8 packed codes, rebuilt lazily from embeddings."""
        if self._codes is None or self._codes_dirty:
            if self.memories:
                E = np.stack([m.embedding for m in self.memories]).astype(np.float32)
                code = E @ self.proj.T
                k = max(min(int(self.n_bits * self.code_keep), code.shape[1]), 1)
                thresh = np.partition(code, -k, axis=1)[:, -k][:, None]
                self._codes = np.packbits((code >= thresh).astype(np.uint8), axis=1)
            else:
                self._codes = np.zeros((0, self.n_bits // 8), dtype=np.uint8)
            self._codes_dirty = False
        return self._codes

    def _hamming(self, q_packed: np.ndarray) -> np.ndarray:
        codes = self._packed_code_matrix()
        xor = np.bitwise_xor(codes, q_packed)
        pc = self._popcount
        if pc is not None:
            return pc(xor).sum(axis=-1, dtype=np.int32)
        return np.unpackbits(xor, axis=-1).sum(axis=-1, dtype=np.int32)

    # ----- lexical index -----
    def _index_entry(self, entry: MemoryEntry):
        toks = _tokenize(entry.text)
        self._entry_tokens[entry.memory_id] = toks
        for t in toks:
            self._lex_index[t].add(entry.memory_id)
            self._df[t] += 1

    def _unindex(self, memory_id: int):
        toks = self._entry_tokens.pop(memory_id, None)
        if not toks:
            return
        for t in toks:
            posting = self._lex_index.get(t)
            if posting:
                posting.discard(memory_id)
                if not posting:
                    del self._lex_index[t]
            if self._df[t] > 0:
                self._df[t] -= 1

    def _reindex_all(self):
        self._lex_index = defaultdict(set)
        self._df = Counter()
        self._entry_tokens = {}
        for m in self.memories:
            self._index_entry(m)

    def _lex_scores(self, q_texts: Iterable[str]) -> np.ndarray:
        """IDF-weighted lexical match ratio per memory, in [0, 1].

        Query tokens ABSENT from the corpus count toward the denominator at max
        IDF — otherwise a query full of unstemmed content words ("study" when
        only "studies" is stored) inflates the ratio for whatever matches the
        remaining function words (measured 2026-09-19 in bench_contradiction).
        """
        n = len(self.memories)
        scores = np.zeros(n, dtype=np.float32)
        if n == 0 or not self._df:
            return scores
        n_docs = max(n, 1)
        idf_max = math.log(1.0 + n_docs)
        matched: Dict[int, float] = {}
        total_idf = 0.0
        for qt in q_texts:
            for tok in _tokenize(qt):
                df = self._df.get(tok, 0)
                idf = math.log(1.0 + n_docs / df) if df else idf_max
                total_idf += idf
                if df:
                    for mid in self._lex_index.get(tok, ()):
                        matched[mid] = matched.get(mid, 0.0) + idf
        if total_idf <= 0:
            return scores
        for i, m in enumerate(self.memories):
            scores[i] = min(matched.get(m.memory_id, 0.0) / total_idf, 1.0)
        return scores

    # ----- vectorized embedding matrix cache -----
    def _emb_matrix(self) -> np.ndarray:
        if self._mat is None or self._mat_dirty:
            if self.memories:
                self._mat = np.stack([m.embedding for m in self.memories]).astype(np.float32)
            else:
                self._mat = np.zeros((0, 384), dtype=np.float32)
            self._mat_dirty = False
        return self._mat

    # ----- store -----
    def remember_text(self, text: str, response: str = "",
                      tags: Optional[list] = None, source: str = "hook",
                      timestamp: Optional[float] = None,
                      force_new: bool = False,
                      compartment: Optional[str] = None,
                      state_key: Optional[str] = None,
                      state_value: Optional[str] = None) -> Dict:
        """Chunked store entry point: long text is split per sentence and each chunk
        goes through dedup/merge; short messages fall back to a single chunk via
        split_chunks' fragment merging.

        timestamp: optional backdated creation time (epoch seconds) for importing
        historical records — affects decay ordering.

        force_new: bypass dedup — every stored chunk becomes a NEW entry
        (consolidation nodes must be new entities, never rewrites of existing
        memories into a different node type).
        compartment: semantic-domain partition, stored as "comp:<name>" tag.

        Returns dict with:
          action: "new" / "merged" / "strengthened" / "rejected" / "mixed"
          counts: {"new": n, "merged": n, "strengthened": n}
          memory_ids: all touched entry ids; chunks: chunks processed
          stored: True only if at least one chunk was stored (new/merged/strengthened)
        """
        if _contains_credential(text):
            # server-side sanitizer: credentials never enter the library,
            # regardless of which write path delivered them
            return {"stored": False, "action": "rejected", "novelty": 0.0,
                    "memory_id": None, "reason": "credential-like content"}
        chunks = [c for c in split_chunks(text) if not _is_junk_chunk(c)]
        # v4 key canonicalisation: normalise BEFORE any dedup/I1 logic so
        # 'User.Phone' and 'user.phone ' can never become separate states
        state_key = _norm_state_key(state_key)

        # v4 atomicity constraint: state_key is only valid for ATOMIC storage.
        # A multi-chunk text with one state_key would let the I1 active-unique
        # rule cascade-supersede its own earlier chunks (different facts!),
        # measured 2026-09-25 -- so multi-chunk + state_key is rejected outright
        # (caller should store one remember() per state, or drop the key).
        if state_key and len(chunks) > 1:
            return {"stored": False, "action": "rejected", "novelty": 0.0,
                    "memory_id": None,
                    "reason": ("state_key requires atomic single-fact text; "
                               f"{len(chunks)} chunks produced -- call "
                               "remember() per state instead"),
                    "counts": {"rejected": len(chunks)},
                    "memory_ids": [], "chunks": len(chunks)}
        counts = {"new": 0, "merged": 0, "strengthened": 0, "rejected": 0}
        ids = []
        last = None
        for c in chunks:
            r = self.remember(c, response=response, tags=tags, source=source,
                              timestamp=timestamp, force_new=force_new,
                              compartment=compartment,
                              state_key=state_key, state_value=state_value)
            counts[r["action"]] = counts.get(r["action"], 0) + 1
            if r.get("memory_id") is not None:
                ids.append(r["memory_id"])
            last = r
        if last is None:
            return {"stored": False, "action": "rejected", "novelty": 0.0,
                    "memory_id": None, "counts": counts, "memory_ids": [], "chunks": 0}
        stored_kinds = [k for k in ("new", "merged", "strengthened") if counts.get(k)]
        stored_any = bool(stored_kinds)
        if sum(counts.values()) == 1:
            action = last["action"]
        elif len(stored_kinds) == 1:
            action = stored_kinds[0]
        else:
            action = "mixed"
        return {"stored": stored_any, "action": action, "novelty": last.get("novelty", 0.0),
                "memory_id": ids[-1] if ids else None, "counts": counts,
                "memory_ids": ids, "chunks": len(chunks)}

    def remember(self, text: str, response: str = "",
                 tags: Optional[list] = None, source: str = "hook",
                 timestamp: Optional[float] = None,
                 force_new: bool = False,
                 compartment: Optional[str] = None,
                 state_key: Optional[str] = None,
                 state_value: Optional[str] = None) -> Dict:
        """Store one chunk with auto-dedup via semantic similarity.

        timestamp: optional backdated creation time (epoch seconds).
        Junk chunks (symbol/table-border debris) are rejected.
        force_new: bypass the dedup/merge branches — always create a new entry
        (used by consolidation; a node must not be retyped by similarity).
        compartment: semantic-domain partition ("flypoet", "erp", ...) —
        stored as a "comp:<name>" tag; recall(compartment=...) filters on it.
        Inspired by the mushroom-body compartment layout: write is domain-
        partitioned, recall is global by default (NawrotLab KC-KC review).

        Returns dict with: stored, action ("new"/"merged"/"strengthened"/"rejected"),
        novelty, memory_id.
        """
        if _is_junk_chunk(text):
            return {"stored": False, "action": "rejected", "novelty": 0.0,
                    "memory_id": None}
        binary, emb = self._encode(text)

        if _contains_credential(text):
            # server-side sanitizer: credentials never enter the library,
            # regardless of which write path delivered them
            return {"stored": False, "action": "rejected", "novelty": 0.0,
                    "memory_id": None, "reason": "credential-like content"}

        # dedup scan, vectorized (max cosine over the cached matrix); superseded
        # entries excluded -- P0: the history layer is never a dedup target, new
        # facts must not be written into nodes default recall cannot see
        active_idx = [] if force_new else [i for i, m in enumerate(self.memories)
                                           if m.superseded_by is None]
        best_match = None
        best_sim = 0.0
        if active_idx:
            M = self._emb_matrix()[active_idx]
            M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
            e = emb / (np.linalg.norm(emb) + 1e-8)
            sims = M @ e
            j = int(np.argmax(sims))
            best_sim = float(sims[j])
            best_match = self.memories[active_idx[j]]

        # Tiered thresholds: short rewritten sentences (e.g. differing only in a date)
        # measured 0.93 on the multilingual model — similar but distinct facts should
        # stay separate entries; corrections are handled by supersede, not merging.
        if len(text) < 30:
            dup_t, merge_t = 0.95, 0.85
        else:
            dup_t, merge_t = 0.92, 0.75

        # A restatement that carries tokens the stored entry does NOT have
        # (a changed number, name, city, time...) is a STATE UPDATE: rewrite
        # the entry text in place no matter the length. The old rule (only
        # longer restatements rewrite) silently dropped 5/20 realistic state
        # updates -- a "my number is now 139..." against the "138..." entry
        # strengthened at sim 0.90 and the new number was never stored
        # (bench_state_fidelity.py, 2026-09-24). Pure restatements without
        # any new token keep the old behavior (access refresh only).
        new_tokens = (_tokenize(text) - _tokenize(best_match.text)
                      ) if best_match is not None else set()

        # v4 keyed-write rule (bug found 2026-10-03): two DIFFERENT
        # state_keys whose texts are similar must never merge or
        # strengthen -- the merge path's state_key ride-along would let
        # the second key OVERWRITE the first (state_lookup then loses the
        # first state entirely). Keyed writes always create their own
        # entry; the I1 active-unique chain below handles same-key
        # replacement.
        if state_key and best_match is not None:
            best_match = None
            best_sim = -1.0

        if best_sim > dup_t and not new_tokens:
            best_match.access_count += 1
            best_match.last_accessed = time.time()
            if state_key:
                # state fields ride along even on a pure strengthen: the
                # caller asserted this entry IS the current state
                best_match.state_key = state_key
                best_match.state_value = state_value
            return {"stored": True, "action": "strengthened",
                    "novelty": 1.0 - best_sim, "memory_id": best_match.memory_id}

        if best_sim > merge_t:
            if _trust_rank_source(source) < _trust_rank_entry(best_match):
                return {"stored": False, "action": "rejected",
                        "novelty": 1.0 - best_sim,
                        "reason": "trust boundary: lower-trust entry cannot rewrite higher-trust entry"}
            # merge zone (merge_t < sim <= dup_t): ANY differing text is
            # treated as the newer statement and rewrites the entry in
            # place -- token-level newness is not enough here (single-digit
            # changes like "Oak Street 5" -> "Oak Street 8" produce no new
            # tokens because _tokenize drops 1-char words). Verbatim
            # duplicates never reach this branch (sim > dup_t).
            if text != best_match.text:
                # v4 lineage: the old text survives as a SUPERSEDED tombstone
                # pointing at the updated entry, so include_superseded=True
                # can recover the previous state (a rewriting merge used to
                # destroy history -- RFC implemented 2026-09-24)
                tombstone = MemoryEntry(
                    text=best_match.text, response=best_match.response,
                    embedding=best_match.embedding,
                    timestamp=best_match.timestamp,
                    last_accessed=best_match.last_accessed,
                    access_count=0, tags=list(best_match.tags),
                    memory_id=self._next_id, source=best_match.source,
                    superseded_by=best_match.memory_id,
                    valid_from=best_match.valid_from
                    or best_match.timestamp,
                    valid_to=time.time(),
                    state_key=best_match.state_key,
                    state_value=None,  # old value is no longer current
                )
                self.memories.append(tombstone)
                self._index_entry(tombstone)
                self._next_id += 1
                self._unindex(best_match.memory_id)
                best_match.text = text
                best_match.embedding = emb
                best_match.updated_at = time.time()
                if state_key:
                    best_match.state_key = state_key
                    best_match.state_value = state_value
                self._index_entry(best_match)
                self._mat_dirty = True
                self._codes_dirty = True
            # merge semantics (explicit): text/embedding may refresh from a
            # longer restatement; source NEVER downgrades (rank order: model >
            # import > hook > auto); creation timestamp and tags are preserved
            # (the age stamp reflects when the fact was first learned); response
            # refreshes only when the restatement provides one.
            if _trust_rank_source(source) >= _trust_rank_entry(best_match):
                best_match.source = source
            if response:
                best_match.response = response
            best_match.access_count += 1
            best_match.last_accessed = time.time()
            return {"stored": True, "action": "merged",
                    "novelty": 1.0 - best_sim, "memory_id": best_match.memory_id}

        now = timestamp if timestamp is not None else time.time()
        if state_key:
            new_rank = _trust_rank_source(source)
            if any(o.superseded_by is None and o.state_key == state_key
                   and _trust_rank_entry(o) > new_rank for o in self.memories):
                # lower-trust entry may be stored as an ordinary note, but cannot
                # claim a state slot currently owned by a higher-trust fact
                state_key = None
                state_value = None
        all_tags = list(tags or [])
        if compartment:
            all_tags.append(f"comp:{compartment}")
        entry = MemoryEntry(
            text=text, response=response,
            embedding=emb, timestamp=now, last_accessed=now,
            access_count=0, tags=all_tags, memory_id=self._next_id,
            source=source,
            valid_from=now,
            state_key=state_key, state_value=state_value,
        )
        self.memories.append(entry)
        # I1 active-unique (v4-rfc): for a given state_key at most one ACTIVE
        # entry -- ALL older active entries with the same key are superseded
        # mechanically (the temporal-state core of V4)
        if state_key:
            for older in self.memories:
                if (older.memory_id != entry.memory_id
                        and older.state_key == state_key
                        and older.superseded_by is None
                        and _trust_rank_entry(older) <= _trust_rank_source(source)):
                    older.superseded_by = entry.memory_id
                    older.valid_to = now
                    self._unindex(older.memory_id)
        self._index_entry(entry)
        self._mat_dirty = True
        self._codes_dirty = True
        if self.enable_hopfield:
            self._hopfield_store(binary)
        self._next_id += 1
        return {"stored": True, "action": "new",
                "novelty": 1.0 - best_sim, "memory_id": entry.memory_id}

    # ----- supersede -----
    def organize(self, apply: bool = False, min_sim: float = 0.80,
                 limit: int = 40) -> dict:
        """Housekeeping pass: retire what two newer facts have already replaced.

        Dreaming here only ever *adds*. Claude's dreams reorganize the whole store,
        which is the half that keeps a library from growing forever. Only the two
        decisions that can be made mechanically are automated here:

        1. two live entries claiming the same `state_key` -- keep the newest
           (the older ones are structurally stale, no judgment needed);
        2. byte-identical texts under the same app -- keep the newest.

        Everything else (near-duplicates, contradictions) is reported, not applied:
        deciding that two similar entries are "the same fact" is a model judgment,
        and a wrong supersede silently hides evidence.

        Returns a dict: counts, ids, and the reported candidate pairs.
        """
        def norm(text: str) -> str:
            return " ".join((text or "").split()).casefold()

        live = [m for m in self.memories if m.superseded_by is None]
        report = {"applied": bool(apply), "stale_states": 0, "stale_state_ids": [],
                  "exact_dups": 0, "exact_dup_ids": [], "candidates": [],
                  "live_before": len(live), "live_after": len(live)}

        # 1. one live entry per state_key
        by_state: Dict[str, List[MemoryEntry]] = defaultdict(list)
        for entry in live:
            key = getattr(entry, "state_key", None)
            if key:
                by_state[key].append(entry)
        for key, group in by_state.items():
            if len(group) < 2:
                continue
            group.sort(key=lambda m: (m.timestamp or 0.0, m.memory_id or 0), reverse=True)
            keep = group[0]
            for stale in group[1:]:
                if apply:
                    ok, _ = self.supersede(stale.memory_id, keep.memory_id)
                    if not ok:
                        continue
                report["stale_state_ids"].append(stale.memory_id)
                report["stale_states"] += 1

        # 2. byte-identical texts
        seen: Dict[str, MemoryEntry] = {}
        # newest first, so the surviving copy is the newest one
        for entry in sorted(live, key=lambda m: (m.timestamp or 0.0, m.memory_id or 0),
                            reverse=True):
            key = norm(entry.text)
            if not key:
                continue
            if key in seen:
                if apply:
                    ok, _ = self.supersede(entry.memory_id, seen[key].memory_id)
                    if not ok:
                        continue
                report["exact_dup_ids"].append(entry.memory_id)
                report["exact_dups"] += 1
            else:
                seen[key] = entry

        if apply and (report["stale_states"] or report["exact_dups"]):
            report["live_after"] = len([m for m in self.memories if m.superseded_by is None])

        # 3. near-duplicates / contradictions: report only
        try:
            report["candidates"] = self.find_contradiction_candidates(
                min_sim=min_sim, limit=limit)
        except Exception:                      # noqa: BLE001 - reporting is optional
            report["candidates"] = []
        return report

    def redact(self, memory_id: int) -> Tuple[bool, str]:
        """Scrub credential-shaped text in place, keeping the entry and its history.

        Deleting a leaked entry destroys the audit trail along with the secret: the
        record that something was known, when, and that it was later withdrawn is
        exactly what an audit needs. Anthropic's memory API carries a `redact`
        operation for the same reason, and a pasted key reached this store on
        2026-11-01, so the store needs the same escape hatch.
        """
        entry = next((m for m in self.memories if m.memory_id == memory_id), None)
        if entry is None:
            return False, f"no entry #{memory_id}"
        hits = 0

        def scrub(text: str) -> str:
            nonlocal hits
            if not text:
                return text
            for pattern in _CRED_REGEX:
                text, count = pattern.subn("[REDACTED]", text)
                hits += count
            for marker in _CRED_PATTERNS:
                if marker in text:
                    text = text.replace(marker, "[REDACTED]")
                    hits += 1
            return text

        entry.text = scrub(entry.text or "")
        entry.response = scrub(entry.response or "")
        if hits == 0:
            return False, "nothing credential-shaped found"
        entry.updated_at = time.time()
        entry.tags = list(entry.tags or []) + [
            "redacted:" + time.strftime("%Y-%m-%dT%H:%M:%S")]
        try:                      # keep the vector honest after a text edit
            entry.embedding = _embed(entry.text)
        except Exception:         # noqa: BLE001 - an un-embeddable redaction still wins
            pass
        return True, f"redacted {hits} match(es) in #{memory_id}"

    def supersede(self, old_id: int, new_id: int) -> Tuple[bool, str]:
        """Mark an entry as superseded by a newer one (excluded from default recall).

        The judgment is made by the calling model (it understands semantics);
        this is the mechanical marker only. Validates both ids, rejects
        self-supersede and cycles (a must never end up superseded by its own
        chain), so superseded_by forms a proper lineage, not arbitrary ints.

        Returns (ok, reason).
        """
        if old_id == new_id:
            return False, "old_id == new_id"
        by_id = {m.memory_id: m for m in self.memories}
        if old_id not in by_id:
            return False, f"old #{old_id} does not exist"
        if new_id not in by_id:
            return False, f"new #{new_id} does not exist"
        if _trust_rank_entry(by_id[new_id]) < _trust_rank_entry(by_id[old_id]):
            return False, (f"trust boundary: {trust_of_entry(by_id[new_id])} entry #{new_id} "
                           f"cannot supersede higher-trust {trust_of_entry(by_id[old_id])} "
                           f"entry #{old_id}")
        cur, seen = new_id, set()
        while cur is not None and cur not in seen:
            if cur == old_id:
                return False, "cycle: new already (transitively) supersedes old"
            seen.add(cur)
            nxt = by_id.get(cur)
            cur = nxt.superseded_by if nxt else None
        if by_id[new_id].superseded_by is not None:
            # supersede means "old is replaced by the CURRENT state new" — a
            # lineage edge into an already-superseded node would point at
            # history instead of the active state (invariant 2026-09-23).
            # Checked AFTER cycles: new == old's own successor is a cycle.
            return False, (f"new #{new_id} is itself superseded by "
                           f"#{by_id[new_id].superseded_by}; supersede old -> that one")
        now_ts = time.time()
        by_id[old_id].superseded_by = new_id
        # v4 temporal validity: the old state stops being true now (used by
        # tombstones and any future valid-window query)
        by_id[old_id].valid_to = now_ts
        return True, "ok"

    # ----- recall -----
    def _get_reranker(self):
        """Lazy cross-encoder (built on first reranked recall, never pickled —
        save() stores only the flag/model name). Torch threads are capped:
        full-core default livelocks against a concurrent training job
        (measured 2026-09-23: first predict 220s+ vs 0.3s capped)."""
        if self._reranker is None:
            import torch
            torch.set_num_threads(min(4, os.cpu_count() or 4))
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.rerank_model, max_length=256)
        return self._reranker

    @staticmethod
    def classify_query(query: str) -> str:
        """Query-type routing (v4-rfc "Memory routing"): a mechanical
        classifier that picks the retrieval strategy per question type.
        Heuristics only -- no LLM. Types: state / history / temporal /
        aggregation / lookup."""
        q = query.lower()
        if any(w in q for w in ("current", "now", "currently", "现在", "当前")):
            return "state"
        if any(w in q for w in ("ever", "used to", "before", "previously",
                                "history", "以前", "曾经", "之前")):
            return "history"
        if any(w in q for w in ("how long", "how many years", "when did",
                                "first", "order", "多久", "什么时候", "先",
                                "顺序")):
            return "temporal"
        if any(w in q for w in ("total", "how many", "how much", "sum",
                                 "count", "一共", "总共", "多少")):
            return "aggregation"
        return "lookup"

    def state_lookup(self, state_key: str) -> Optional[MemoryEntry]:
        """V4 direct entity-state lookup: the CURRENT entry for a state_key
        (I1 active-unique guarantees at most one). Returns None if unknown."""
        for m in self.memories:
            if m.state_key == state_key and m.superseded_by is None:
                return m
        return None

    def state_history(self, state_key: str) -> List[MemoryEntry]:
        """V4 history query: all entries for a state_key, chronological
        (current entry last). Superseded entries ARE included -- that is the
        point."""
        out = [m for m in self.memories
               if m.state_key == state_key]
        out.sort(key=lambda m: m.valid_from or m.timestamp)
        return out

    def lineage(self, memory_id: int, max_depth: int = 4,
                max_entries: int = 6) -> List["MemoryEntry"]:
        """Entries that this one replaced, oldest first, plus the entry itself.

        Follows ``superseded_by`` backwards (new -> old). This is the audit trail
        the store keeps: an active entry is the current state, its ancestors are
        the historical states. Bounded so a long chain cannot flood a prompt.
        """
        by_id = {m.memory_id: m for m in self.memories}
        if memory_id not in by_id:
            return []
        reverse = defaultdict(list)
        for m in self.memories:
            if m.superseded_by is not None:
                reverse[m.superseded_by].append(m)
        seen = {memory_id}
        frontier = [memory_id]
        ancestors = []
        for _ in range(max(0, int(max_depth))):
            nxt = []
            for cur in frontier:
                for old in reverse.get(cur, []):
                    if old.memory_id in seen:
                        continue
                    seen.add(old.memory_id)
                    ancestors.append(old)
                    nxt.append(old.memory_id)
            frontier = nxt
            if not frontier:
                break
        ancestors.sort(key=lambda m: (m.valid_from or m.timestamp or 0.0,
                                      m.memory_id or 0))
        ordered = ancestors + [by_id[memory_id]]
        return ordered[-max(1, int(max_entries)):]

    def recall(self, query: str, top_k: int = 5,
               include_superseded: Optional[bool] = None,
               two_stage: Optional[bool] = None,
               compartment: Optional[str] = None) -> List[Tuple[MemoryEntry, float, float]]:
        """Hybrid recall: vectorized semantic similarity (max over query chunks)
        × power-law decay + IDF lexical boost (exact identifiers), superseded
        entries excluded unless include_superseded=True.

        compartment: restrict to entries tagged "comp:<name>" (semantic-domain
        partition, mushroom-body compartment style: write partitioned, read
        global by default). None = all compartments.

        Ranking semantics (be precise): candidate ORDER on the main path comes
        from reciprocal-rank fusion of the dense ranking and the lexical
        ranking (RRF k=60, pool 200). Decay, source weights and the eff score
        do NOT reorder the main path — they surface in the returned
        effective_score column and order candidates inside two_stage mode.
        Whether decay*source should rerank AFTER fusion is measured by the
        state10/state20 arms in bench_rerank_full.py.

        two_stage: Hamming prefilter over packed sparse codes, then dense rerank
        on the top-C candidates (constructor: two_stage=True, hamming_candidates).
        Usage preconditions in README "Two-stage retrieval" — enable only for
        large libraries (N >= ~5000); below that the dense path is faster.

        Returns top_k of (memory, semantic_sim, effective_score).
        """
        if not self.memories:
            return []
        comp_tag = f"comp:{compartment}" if compartment else None
        if comp_tag and not any(comp_tag in m.tags for m in self.memories):
            return []  # unknown compartment: empty, not a silent global search
        # query-type routing: history questions automatically include
        # superseded entries (the caller no longer has to remember this flag)
        if include_superseded is None:
            include_superseded = self.classify_query(query) == "history"
        q_texts = split_chunks(query) or [query]
        Q = np.stack([_embed(qt) for qt in q_texts])
        qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8)
        now = time.time()
        use_2s = self.two_stage if two_stage is None else two_stage

        if use_2s:
            # stage 1: Hamming prefilter over packed codes (query code = OR-union
            # of per-chunk codes — a prefilter must widen, not narrow)
            q_packed = self._query_code(list(Q))
            ham = self._hamming(q_packed)
            c = min(self.hamming_candidates, len(self.memories))
            cand = np.argsort(ham, kind="stable")[:c]
            # candidate eligibility (unified with the main path, 2026-09-24):
            # superseded entries must not consume the candidate budget
            if not include_superseded:
                cand = np.array([i for i in cand
                                 if self.memories[int(i)].superseded_by is None],
                                dtype=int)
            if comp_tag:
                cand = np.array([i for i in cand
                                 if f"comp:{compartment}" in self.memories[int(i)].tags],
                                dtype=int)
            # stage 2: dense rerank on candidates only
            Mc = self._emb_matrix()[cand]
            mnc = Mc / (np.linalg.norm(Mc, axis=1, keepdims=True) + 1e-8)
            sim_cand = (qn @ mnc.T).max(axis=0)
            mems = [self.memories[int(i)] for i in cand]
            last = np.array([m.last_accessed for m in mems], dtype=np.float64)
            acc = np.array([m.access_count for m in mems], dtype=np.float64)
            # decay semantics unified with the main path: DA-gated per-entry tau
            taus_c = np.array([self._decay_tau_for(m) for m in mems],
                              dtype=np.float64)
            dw_c = np.minimum(((1.0 + (now - last) / taus_c) ** -0.5)
                              * (1.0 + 0.5 * np.log2(1.0 + acc)), 1.0)
            lex_cand = self._lex_scores(q_texts)[cand]
            sw_c = np.array([SOURCE_WEIGHT.get(m.source, 1.0) for m in mems],
                            dtype=np.float32)
            eff_c = dw_c * sw_c * (sim_cand + LEX_WEIGHT * lex_cand)
            order = cand[np.argsort(-eff_c)]
            results = []
            for idx in order:
                m = self.memories[int(idx)]
                pos = int(np.where(cand == idx)[0][0])
                results.append((m, float(sim_cand[pos]), float(eff_c[pos])))
                if len(results) >= top_k:
                    break
            # rehearsal side effect on returned candidates only (prefilter mode:
            # non-candidates were never scored)
            for m, _, _ in results:
                m.last_accessed = now
                m.access_count += 1
            return results

        M = self._emb_matrix()
        qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8)
        mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
        sim_vec = (qn @ mn.T).max(axis=0)                      # (N,)

        now = time.time()
        last = np.array([m.last_accessed for m in self.memories], dtype=np.float64)
        acc = np.array([m.access_count for m in self.memories], dtype=np.float64)
        taus = np.array([self._decay_tau_for(m) for m in self.memories], dtype=np.float64)
        dw = np.minimum(((1.0 + (now - last) / taus) ** -0.5)
                        * (1.0 + 0.5 * np.log2(1.0 + acc)), 1.0)
        if include_superseded:
            # history mode: an explicit lookup of what was true back then.
            # Entries are retrieved for their content, immune to decay —
            # archived, not forgotten.
            dw = np.ones_like(dw)

        lex_vec = self._lex_scores(q_texts)
        src_w = np.array([SOURCE_WEIGHT.get(m.source, 1.0) for m in self.memories],
                         dtype=np.float32)
        eff = dw * src_w * (sim_vec + LEX_WEIGHT * lex_vec)

        # lexical channel as a separate ranked list for RRF fusion with the
        # semantic ranking (each channel covers what the other misses).
        # Zero-score entries must NOT fill the lexical pool: a query with no
        # lexical overlap would otherwise hand arbitrary entries an RRF vote
        # (external review finding, fixed 2026-09-24).
        lex_sorted = np.argsort(-lex_vec)
        lex_order = np.array([int(i) for i in lex_sorted if lex_vec[i] > 0][:200],
                             dtype=int)
        dense_order = np.argsort(-sim_vec)[:200]
        fused = {}
        for rank, idx in enumerate(dense_order):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (60 + rank)
        for rank, idx in enumerate(lex_order):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (60 + rank)
        order = np.array(sorted(fused, key=lambda i: -fused[i]))

        if self.enable_rerank and len(order) > 1:
            # cross-encoder rerank of the fused pool. Superseded entries are
            # excluded BEFORE pooling so a dead entry cannot burn a rerank slot.
            pool = [int(i) for i in order[:self.rerank_pool]
                    if include_superseded or self.memories[int(i)].superseded_by is None]
            pool = pool[:self.rerank_pool]
            if len(pool) > 1:
                pairs = [(query, self.memories[i].text) for i in pool]
                ce = self._get_reranker().predict(pairs, batch_size=8,
                                                  show_progress_bar=False)
                order = np.array([pool[i] for i in np.argsort(-np.asarray(ce))])

        results = []
        for idx in order:
            m = self.memories[int(idx)]
            if m.superseded_by is not None and not include_superseded:
                continue
            if comp_tag and f"comp:{compartment}" not in m.tags:
                continue
            results.append((m, float(sim_vec[idx]), float(eff[idx])))
            if len(results) >= top_k:
                break

        # rehearsal = reactivation: only entries actually INJECTED into the
        # caller's context get refreshed. The earlier wide rule (refresh every
        # entry with sim>0.5) made ALL entries immortal -- measured 2026-09-20:
        # 100% pinned at retention 1.0, decay inert, cleanup never fires
        # (bench_rehearsal_sim.py). Rehearsal must stay scarce to mean anything.
        for m, _, _ in results:
            m.last_accessed = now
            m.access_count += 1
        return results

    def find_contradiction_candidates(self, min_sim: float = 0.92,
                                      limit: int = 20,
                                      pool_limit: int = 0,
                                      offset: int = 0,
                                      block: int = 512) -> List[Dict]:
        """Candidate contradictions: pairs whose similarity exceeds `min_sim` but
        whose texts differ -- same slot, possibly conflicting values.

        Only candidates; the calling model decides supersede vs merge. No LLM here.

        The first version built the full similarity matrix. At 20,545 entries that
        is 20545^2 floats (~1.7 GB) and a Python double loop over 4.2e8 pairs: it
        either died or returned nothing, and the caller could not tell. This walks
        the pool in row blocks, keeps the best few neighbours per row, and caps the
        pool to the most recent `pool_limit` live entries -- duplicates come from
        recent work, not from two years ago.
        """
        live = [m for m in self.memories if m.superseded_by is None]
        if len(live) < 2:
            return []
        # Newest first, then a rotating window: `offset` lets successive runs walk
        # the WHOLE library without paying O(n^2) in one pass. pool_limit=0 means
        # "everything from offset to the end" (chunked, so memory stays bounded).
        live = sorted(live, key=lambda m: m.timestamp or 0.0, reverse=True)
        total = len(live)
        start = int(offset) % total if total else 0
        live = live[start:]
        if pool_limit and int(pool_limit) > 0:
            live = live[:max(2, int(pool_limit))]
        # build the matrix from the pooled entries' own vectors (no O(n^2) lookups)
        M = np.vstack([np.asarray(m.embedding, dtype=np.float32) for m in live])
        norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-8
        Mn = M / norms
        n = Mn.shape[0]
        neighbours = max(1, min(5, n - 1))
        out: List[Dict] = []
        for start in range(0, n, block):
            chunk = Mn[start:start + block]
            sims = chunk @ Mn.T
            for row in range(chunk.shape[0]):
                i = start + row
                row_sims = sims[row]
                row_sims[:i + 1] = -1.0          # only j > i, skip self
                if n - 1 - i <= neighbours:
                    candidates = np.argsort(-row_sims)[: max(1, n - 1 - i)]
                else:
                    candidates = np.argpartition(-row_sims, neighbours)[:neighbours]
                for j in candidates:
                    j = int(j)
                    if j <= i:
                        continue
                    similarity = float(row_sims[j])
                    if similarity < min_sim:
                        continue
                    a, b = live[i], live[j]
                    if (a.text or "") == (b.text or ""):
                        continue                 # exact duplicate, not a contradiction
                    out.append({"a_id": a.memory_id, "b_id": b.memory_id,
                                "sim": round(similarity, 3),
                                "a_text": (a.text or "")[:120],
                                "b_text": (b.text or "")[:120],
                                "a_trust": trust_of_entry(a),
                                "b_trust": trust_of_entry(b)})
                    if len(out) >= limit:
                        return out
        return out

    def digest_buckets(self, buckets: int = 8, per_bucket: int = 12,
                       recent_days: float = 0.0, per_entry_chars: int = 140) -> List[Dict]:
        """Group the live library into a handful of topic buckets for a macro pass.

        A daily reorganization cannot read 17k entries; it needs a representative
        digest. Buckets come from the dominant topic tag (``comp:*``), else the app
        tag, and within a bucket the most recently touched entries are taken first.
        """
        live = [m for m in self.memories if m.superseded_by is None]
        if recent_days and float(recent_days) > 0:
            cutoff = time.time() - float(recent_days) * 86400.0
            fresh = [m for m in live if (m.timestamp or 0.0) >= cutoff]
            if fresh:
                live = fresh

        groups: Dict[str, List[MemoryEntry]] = defaultdict(list)
        for entry in live:
            name = ""
            for tag in (entry.tags or []):
                if isinstance(tag, str) and tag.startswith("comp:"):
                    name = tag[5:]
                    break
            if not name:
                for tag in (entry.tags or []):
                    if isinstance(tag, str) and tag.startswith("app:"):
                        name = tag[4:]
                        break
            groups[name or "other"].append(entry)

        ordered = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)
        out = []
        for name, entries in ordered[:max(1, int(buckets))]:
            entries = sorted(entries, key=lambda m: (m.access_count or 0, m.timestamp or 0.0),
                             reverse=True)[:max(1, int(per_bucket))]
            out.append({
                "bucket": name,
                "total": len(groups[name]),
                "entries": [{"id": m.memory_id,
                             "date": time.strftime("%Y-%m-%d", time.localtime(m.timestamp or 0.0)),
                             "uses": m.access_count or 0,
                             "text": (m.text or "")[:max(20, int(per_entry_chars))]} for m in entries],
            })
        return out

    def find_clusters(self, min_sim: float = 0.86, limit: int = 10,
                      min_size: int = 3, max_size: int = 8,
                      pool_limit: int = 0, offset: int = 0,
                      block: int = 512) -> List[Dict]:
        """Groups of entries that all say the same thing (3+ members).

        Pairwise merging handles two; three or more synonyms of one fact need a
        cluster, otherwise the merge runs get cheaper each time without ever
        converging. Connected components over the near-duplicate graph: any two
        members above `min_sim` join the same cluster (transitive by design -- the
        model still gets the final say on the whole group).
        """
        live = [m for m in self.memories if m.superseded_by is None]
        if len(live) < max(2, int(min_size)):
            return []
        live = sorted(live, key=lambda m: m.timestamp or 0.0, reverse=True)
        total = len(live)
        start_at = int(offset) % total if total else 0
        live = live[start_at:]
        if pool_limit and int(pool_limit) > 0:
            live = live[:max(2, int(pool_limit))]
        M = np.vstack([np.asarray(m.embedding, dtype=np.float32) for m in live])
        Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
        n = Mn.shape[0]
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        neighbours = max(1, min(8, n - 1))
        for chunk_start in range(0, n, block):
            chunk = Mn[chunk_start:chunk_start + block]
            sims = chunk @ Mn.T
            for row in range(chunk.shape[0]):
                i = chunk_start + row
                row_sims = sims[row]
                row_sims[:i + 1] = -1.0
                if n - 1 - i <= neighbours:
                    candidates = np.argsort(-row_sims)[: max(1, n - 1 - i)]
                else:
                    candidates = np.argpartition(-row_sims, neighbours)[:neighbours]
                for j in candidates:
                    j = int(j)
                    if j > i and float(row_sims[j]) >= min_sim:
                        union(i, j)

        groups: Dict[int, List[int]] = defaultdict(list)
        for i in range(n):
            groups[find(i)].append(i)
        clusters = []
        for members in sorted(groups.values(), key=len, reverse=True):
            if len(members) < max(2, int(min_size)):
                continue
            members = members[:max(2, int(max_size))]
            ids = [live[i].memory_id for i in members]
            clusters.append({
                "ids": ids,
                "size": len(ids),
                "texts": [(live[i].text or "")[:160] for i in members],
                "trusts": [trust_of_entry(live[i]) for i in members],
                "newest": max((live[i].timestamp or 0.0) for i in members),
            })
            if len(clusters) >= max(1, int(limit)):
                break
        return clusters

    def vacuum(self, older_than_days: float = 30.0, apply: bool = False) -> dict:
        """Physically drop entries that were retired long ago.

        Superseding keeps history, which is the point -- but a retired entry still
        occupies the pickle and the embedding matrix. Dreaming + organize already
        shrink the *live* set; this is the only operation that shrinks the *file*.
        Anything retired inside the window is kept, so a recent rollback stays
        possible.
        """
        cutoff = time.time() - max(0.0, float(older_than_days)) * 86400.0
        doomed = []
        for entry in self.memories:
            if entry.superseded_by is None:
                continue
            when = getattr(entry, "valid_to", None) or getattr(entry, "updated_at", None)
            if when is None:
                # no retirement stamp: fall back to the entry's own age
                when = entry.timestamp or 0.0
            if when < cutoff:
                doomed.append(entry.memory_id)
        report = {"candidates": len(doomed), "removed": 0, "ids": doomed[:20],
                  "before": len(self.memories), "after": len(self.memories),
                  "cutoff_days": float(older_than_days)}
        if apply and doomed:
            drop = set(doomed)
            self.memories = [m for m in self.memories if m.memory_id not in drop]
            report["removed"] = len(doomed)
            report["after"] = len(self.memories)
            # drop every derived cache: the id space and the matrix both changed
            self._mat = None
            self._mat_dirty = True
            self._codes = None
            self._codes_dirty = True
        return report

    def fading_valuable(self, decay_threshold: float = 0.5,
                        limit: int = 10) -> List[MemoryEntry]:
        """High-value (model/import-judged) entries whose decay weight has
        fallen below decay_threshold -- the "will fade soon unless rehearsed"
        list used by insight triggers."""
        now = time.time()
        out = []
        for m in self.memories:
            if m.source not in ("model", "import"):
                continue
            if m.superseded_by is not None:
                continue
            dw = self._decay_weight(m)
            if dw < decay_threshold:
                out.append(m)
        out.sort(key=lambda m: self._decay_weight(m))
        return out[:limit]

    def recent(self, minutes: float = 90, limit: int = 12) -> List[MemoryEntry]:
        """Working-memory trail: entries captured within the last `minutes`,
        chronological, superseded excluded. This is the compression-protection
        channel — context compaction destroys the recent narrative thread, and
        no semantic query can recover a deictic reference like "that thing from
        just now"; the time-ordered trail can."""
        cutoff = time.time() - minutes * 60
        trail = [m for m in self.memories
                 if m.timestamp >= cutoff and m.superseded_by is None]
        trail.sort(key=lambda m: m.timestamp)
        return trail[-limit:]

    @staticmethod
    def _cut(text: str, n: int) -> str:
        """Truncate at a sentence boundary when possible (a hard cut can turn
        'don't use A, use B' into 'don't use A' -- measured concern, 2026-09-21)."""
        if len(text) <= n:
            return text
        cut = text[:n]
        for p in ("。", "！", "？", ".", "!", "?", "；", ";"):
            i = cut.rfind(p)
            if i >= n * 0.5:
                return cut[:i + 1]
        return cut

    def session_pack(self, minutes: float = 180,
                     trail_limit: int = 15, conclusions_limit: int = 5) -> str:
        """Compression-recovery pack: the recent session trail plus the active
        long-term conclusions. Injected by the SessionStart(compact) hook right
        after the host compresses a conversation. Lines carry memory ids so the
        model can supersede/forget from the pack. Empty string when there is
        nothing to recover."""
        now = time.time()
        trail = self.recent(minutes=minutes, limit=trail_limit)
        conclusions = sorted((m for m in self.memories
                              if m.source == "model" and m.superseded_by is None),
                             key=lambda m: -m.timestamp)[:conclusions_limit]
        parts = []
        if trail:
            lines = [f"  [#{m.memory_id} | "
                     f"{time.strftime('%H:%M', time.localtime(m.timestamp))} | "
                     f"{m.source}] {self._cut(m.text, 120)}" for m in trail]
            parts.append("RECENT SESSION TRAIL (oldest → newest):\n" + "\n".join(lines))
        if conclusions:
            lines = [f"  [#{m.memory_id} | "
                     f"{time.strftime('%m-%d %H:%M', time.localtime(m.timestamp))} | "
                     f"{m.source}] {self._cut(m.text, 140)}" for m in conclusions]
            parts.append("ACTIVE LONG-TERM CONCLUSIONS (newest first):\n" + "\n".join(lines))
        return "\n".join(parts)

    def decay_cleanup(self, min_retention: float = 0.1,
                      protect_model_stored: bool = False) -> int:
        """Directed forgetting (cf. the directed-forgetting shower, REPORT_MEM §③):
        prune entries whose retention fell below min_retention.

        protect_model_stored=True implements the asymmetry measured in
        forgetting_shower.py — forgetting must target fine detail, not backbone:
        model/import-stored entries (judged worth keeping) are only pruned when
        retention falls below min_retention/3, while unjudged hook chatter is
        pruned at the full threshold.
        """
        removed = 0
        removed_ids = set()
        surviving = []
        for mem in self.memories:
            dw = self._decay_weight(mem)
            threshold = min_retention
            if protect_model_stored and mem.source in ("model", "import"):
                threshold = min_retention / 3.0
            if dw >= threshold:
                surviving.append(mem)
            else:
                removed += 1
                removed_ids.add(mem.memory_id)
                self._unindex(mem.memory_id)
        if removed:
            self.memories = surviving
            self._mat_dirty = True
            # evidence-graph hygiene, same policy as forget(): pruning must
            # not leave dangling evidence_ids on surviving consolidation nodes
            for m in self.memories:
                if m.evidence_ids and (removed_ids & set(m.evidence_ids)):
                    m.evidence_ids = [x for x in m.evidence_ids
                                      if x not in removed_ids]
        self._codes_dirty = True
        return removed

    def forget(self, memory_id: int) -> Optional[str]:
        """Targeted forgetting: hard-delete one entry by id (Berry et al. 2018:
        active forgetting is a function, not a failure). Returns the deleted
        text, or None if the id does not exist.

        Evidence-graph policy: the deleted id is also removed from every
        remaining entry's evidence_ids — dangling references would silently
        corrupt the inspectable evidence graph."""
        for i, mem in enumerate(self.memories):
            if mem.memory_id == memory_id:
                self._unindex(memory_id)
                text = mem.text
                self.memories.pop(i)
                self._mat_dirty = True
                self._codes_dirty = True
                for m in self.memories:
                    if memory_id in m.evidence_ids:
                        m.evidence_ids = [x for x in m.evidence_ids
                                          if x != memory_id]
                return text
        return None

    @property
    def size(self):
        return len(self.memories)


# ===== Persistence =====
def save(memory: SmartMemory, path: str):
    """Save to disk (embeddings + metadata; W is rebuilt on load)."""
    data = {
        "schema": "3.2",
        "embedder": _model_name(),          # identity of the embedding model
        "config": {                          # runtime flags, honored on load
            "enable_hopfield": memory.enable_hopfield,
            "two_stage": memory.two_stage,
            "hamming_candidates": memory.hamming_candidates,
            "enable_rerank": memory.enable_rerank,
            "rerank_pool": memory.rerank_pool,
            "rerank_model": memory.rerank_model,
        },
        "memories": [
            {
                "text": m.text, "response": m.response,
                "embedding": m.embedding.tolist(),
                "timestamp": m.timestamp, "last_accessed": m.last_accessed,
                "access_count": m.access_count, "tags": m.tags,
                "memory_id": m.memory_id,
                "superseded_by": m.superseded_by,
                "source": m.source,
                "evidence_ids": list(m.evidence_ids),
                "updated_at": m.updated_at,
                "valid_from": m.valid_from,
                "valid_to": m.valid_to,
                "state_key": m.state_key,
                "state_value": m.state_value,
            } for m in memory.memories
        ],
        "_next_id": memory._next_id,
        "n_bits": memory.n_bits,
        "decay_tau": memory.decay_tau,
        # legacy alias so an older code version can still load this file
        "decay_half_life": memory.decay_tau,
    }
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load(path: str, enable_hopfield: Optional[bool] = None) -> SmartMemory:
    """Load from disk. Accepts both the current schema (decay_tau, source,
    superseded_by, config, embedder) and the legacy one (decay_half_life only).
    enable_hopfield: None = honor the config stored in the file."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    tau = data.get("decay_tau") or data.get("decay_half_life") or 2592000.0
    cfg = data.get("config") or {}
    hop = enable_hopfield if enable_hopfield is not None else cfg.get("enable_hopfield", False)
    mem = SmartMemory(n_bits=data["n_bits"], decay_tau=tau, enable_hopfield=hop,
                      two_stage=cfg.get("two_stage", False),
                      hamming_candidates=cfg.get("hamming_candidates", 100),
                      enable_rerank=cfg.get("enable_rerank", False),
                      rerank_pool=cfg.get("rerank_pool", 10),
                      rerank_model=cfg.get(
                          "rerank_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    stored_embedder = data.get("embedder")
    if stored_embedder and stored_embedder != _model_name():
        # embeddings were produced by a different model: retrieval quality is
        # degraded until the library is re-embedded -- fail loud in the log
        sys.stderr.write(f"[flymemory] WARNING: library embedded with '{stored_embedder}', "
                         f"current model is '{_model_name()}' -- re-embed recommended\n")
    mem._next_id = data.get("_next_id", len(data["memories"]))
    for md in data["memories"]:
        entry = MemoryEntry(
            text=md["text"], response=md["response"],
            embedding=np.array(md["embedding"], dtype=np.float32),
            timestamp=md["timestamp"], last_accessed=md["last_accessed"],
            access_count=md["access_count"], tags=md["tags"],
            memory_id=md["memory_id"],
            superseded_by=md.get("superseded_by"),
            source=md.get("source", "auto"),
            updated_at=md.get("updated_at"),
            valid_from=md.get("valid_from"),
            valid_to=md.get("valid_to"),
            state_key=md.get("state_key"),
            state_value=md.get("state_value"),
            evidence_ids=list(md.get("evidence_ids", [])),
        )
        mem.memories.append(entry)
        if mem.enable_hopfield:
            mem._hopfield_store(mem._binary_from_emb(entry.embedding))
    mem._mat_dirty = True
    mem._reindex_all()
    return mem
