"""Budget-aware recall packing (dsh-flymemory adaptation).

The measured k-sweep (LongMemEval oracle, 2026-10-30) is monotone in how much
history reaches the reader: top-5 40.0%, top-10 44.2%, top-20 49.2%, top-50 56.7%.
So a fixed entry count is the wrong knob -- a *character budget* is: fill the
prompt with as many full entries as fit, best first, and stop.

Pure here so it can be tested without torch, the model, or the server.
"""


def pack(entries, budget_chars=6000, per_entry_chars=600, header=None):
    """Lay out entries best-first until the budget is spent.

    `entries` is an iterable of (label, text): `label` already carries the id and
    metadata line. `header` defaults to ``[memory block: N entries, C chars]``;
    pass a template with ``{taken}``/``{used}`` to label another section.
    Returns (block, stats) where stats holds how many entries were packed, how
    many characters were used, and how many were left out.
    """
    budget_chars = max(200, int(budget_chars))
    per_entry_chars = max(80, int(per_entry_chars))
    blocks, used, taken = [], 0, 0
    total = 0
    for label, text in entries:
        total += 1
        body = (text or "").strip()
        if len(body) > per_entry_chars:
            body = body[: per_entry_chars - 1] + "…"
        piece = f"{label}\n{body}"
        if used + len(piece) + 2 > budget_chars:
            continue
        blocks.append(piece)
        used += len(piece) + 2
        taken += 1
    if header is None:
        header = "[memory block: {taken} entries, {used} chars]"
    header_line = header.format(taken=taken, used=used, skipped=total - taken)
    return "\n\n".join([header_line] + blocks), {"taken": taken, "used": used,
                                                   "skipped": total - taken}


def top_sim(line):
    """Pull the similarity out of a `[#12 | 0.83 | ...]` line, or None."""
    import re
    match = re.search(r"\[#(\d+)\s*\|\s*([0-9.]+)", line or "")
    return float(match.group(2)) if match else None


def batch_key(app, timestamp, window_s=2.0):
    """Group key for "the same capture batch": same app, same ~2s window.

    The engine stores one entry per sentence, each with its own timestamp a few
    milliseconds apart, so the entries produced by one captured message share an
    app and a tiny time window. That is the parent grouping available without a
    schema change (a real session id would be better, and is a follow-up).
    """
    return (str(app or ""), int(float(timestamp) // max(0.5, float(window_s))))


def group_by_batch(hits, window_s=2.0, parents=3):
    """Map the closest hits to their capture batches, best batch first.

    `hits` is an iterable of (entry, sim) or (entry, sim, score). Returns a list of
    (key, best_sim), at most `parents` entries.
    """
    best = {}
    for hit in hits:
        entry, sim = hit[0], hit[1]
        key = batch_key(getattr(entry, "app", "") or app_tag(entry),
                        entry.timestamp, window_s)
        if key not in best or sim > best[key]:
            best[key] = sim
    return sorted(best.items(), key=lambda item: -item[1])[:parents]


def app_tag(entry):
    for tag in getattr(entry, "tags", []) or []:
        if isinstance(tag, str) and tag.startswith("app:"):
            return tag[4:]
    return ""

def group_of(entry):
    """The evidence group a hit belongs to: its comp: topic tag, else app:."""
    for tag in getattr(entry, "tags", []) or []:
        if isinstance(tag, str) and tag.startswith("comp:"):
            return tag
    for tag in getattr(entry, "tags", []) or []:
        if isinstance(tag, str) and tag.startswith("app:"):
            return tag
    return ""


def _cosine(a, b):
    try:
        dot = 0.0
        na = 0.0
        nb = 0.0
        for x, y in zip(a, b):
            x = float(x); y = float(y)
            dot += x * y; na += x * x; nb += y * y
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / ((na ** 0.5) * (nb ** 0.5))
    except (TypeError, ValueError):
        return 0.0


def diverse_order(sims, embeddings=None, groups=None,
                  redundancy_penalty=0.2, group_penalty=0.1):
    """Greedy complementary selection order (xMemory-inspired MMR style).

    Flat top-k over agent memory tends to pick several near-duplicates. Starting
    from the best hit, each next hit gets `sim - redundancy_penalty * max cosine
    to already selected - group_penalty * times its group was already selected`.
    Pure function; returns the original indices in chosen order.
    """
    n = len(sims)
    remaining = list(range(n))
    selected = []
    group_counts = {}
    while remaining:
        best_idx = None
        best_score = None
        for i in remaining:
            penalty = 0.0
            if embeddings is not None and embeddings[i] is not None:
                max_cos = 0.0
                for j in selected:
                    if embeddings[j] is not None:
                        c = _cosine(embeddings[i], embeddings[j])
                        if c > max_cos:
                            max_cos = c
                penalty += float(redundancy_penalty) * max_cos
            g = groups[i] if groups is not None and i < len(groups) else ""
            if g:
                penalty += float(group_penalty) * group_counts.get(g, 0)
            score = float(sims[i]) - penalty
            if best_score is None or score > best_score:
                best_score = score
                best_idx = i
        selected.append(best_idx)
        remaining.remove(best_idx)
        g = groups[best_idx] if groups is not None and best_idx < len(groups) else ""
        if g:
            group_counts[g] = group_counts.get(g, 0) + 1
    return selected

