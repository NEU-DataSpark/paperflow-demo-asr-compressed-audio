"""Word errors per block of reference words, for the interval of rules/wer-interval.yaml.

Used by tools/score.py and tools/score_followup.py. A block is a run of BLOCK_WORDS consecutive normalized
reference words of one recording (the last block of a recording is shorter). Substitutions and deletions count in
the block of the reference word they concern; an insertion counts in the block of the reference word it is inserted
before (after the last word: the last block). Summed over the blocks, the counts equal the totals of the alignment.
"""
from __future__ import annotations

BLOCK_WORDS = 200
HEADER = ["block", "n_ref_words", "substitutions", "deletions", "insertions", "errors"]


def block_counts(output, n_ref: int) -> list[list[int]]:
    """Return one row per block: [block, n_ref_words, substitutions, deletions, insertions, errors]."""
    n_blocks = (n_ref + BLOCK_WORDS - 1) // BLOCK_WORDS
    rows = [[b, min(BLOCK_WORDS, n_ref - b * BLOCK_WORDS), 0, 0, 0, 0] for b in range(n_blocks)]
    for chunk in output.alignments[0]:
        if chunk.type in ("substitute", "delete"):
            col = 2 if chunk.type == "substitute" else 3
            for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                rows[i // BLOCK_WORDS][col] += 1
        elif chunk.type == "insert":
            pos = min(chunk.ref_start_idx, n_ref - 1)
            rows[pos // BLOCK_WORDS][4] += chunk.hyp_end_idx - chunk.hyp_start_idx
    for r in rows:
        r[5] = r[2] + r[3] + r[4]
    totals = [sum(r[i] for r in rows) for i in (1, 2, 3, 4)]
    expected = [n_ref, output.substitutions, output.deletions, output.insertions]
    if totals != expected:
        raise SystemExit(f"block counts {totals} do not add up to the alignment {expected}")
    return rows
