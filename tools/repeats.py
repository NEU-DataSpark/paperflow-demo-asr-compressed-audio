"""Inserted words that repeat nearby recognized text, and join points of chunked decoding.

Used by tools/score_revision.py and tools/revision_products.py. An insertion is a run of hypothesis words that the
alignment against the reference places between two reference words. It counts as a repeat when at least half of its
word trigrams also occur in the WINDOW hypothesis words before or after it (the run itself left out). Runs shorter
than three words have no trigram and never count as a repeat, so the count is a lower bound.

Chunked decoding (chunk_length_s=30 with the pipeline's default stride of chunk_length_s / 6 = 5 s on each side)
reads windows that start every 20 s; two neighbouring windows overlap from 20(i+1) s to 20(i+1) + 10 s of the
decoded audio and their texts are merged in that overlap, nominally at its middle, 20i + 25 s.
"""
from __future__ import annotations

WINDOW = 100
MIN_WORDS = 3
STEP_S = 20.0
FIRST_JOIN_S = 25.0


def trigrams(words: list[str]) -> list[tuple[str, ...]]:
    return [tuple(words[i:i + 3]) for i in range(len(words) - 2)]


def insertion_spans(output) -> list[tuple[int, int, bool]]:
    """(start, end, repeat) of each inserted run of hypothesis words, with hypothesis word indices [start, end)."""
    hyp = output.hypotheses[0]
    spans = []
    for chunk in output.alignments[0]:
        if chunk.type != "insert":
            continue
        a, b = chunk.hyp_start_idx, chunk.hyp_end_idx
        repeat = False
        if b - a >= MIN_WORDS:
            context = set(trigrams(hyp[max(0, a - WINDOW):a] + ["<run>"] + hyp[b:b + WINDOW]))
            grams = trigrams(hyp[a:b])
            repeat = sum(g in context for g in grams) >= len(grams) / 2
        spans.append((a, b, repeat))
    return spans


def join_distance(t: float) -> float:
    """Seconds from t (in the decoded audio) to the nearest nominal join point 20i + 25 s (i >= 0)."""
    if t <= FIRST_JOIN_S:
        return FIRST_JOIN_S - t
    phase = (t - FIRST_JOIN_S) % STEP_S
    return min(phase, STEP_S - phase)
