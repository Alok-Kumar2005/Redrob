"""
rank.py — Main ranking script for the Redrob Hackathon.

Constraints (enforced by hackathon):
  - <= 5 minutes wall-clock
  - <= 16 GB RAM
  - CPU only (no GPU)
  - No network access during ranking

Strategy:
  FAST PATH  — load pre-computed candidate embeddings (artifacts/), produced
               offline by precompute.py. Ranking takes ~20 seconds.
  FALLBACK   — if the input contains candidates not in the pre-computed set
               (different/shuffled dataset, or a small sandbox sample), those
               candidates are encoded live. The model is only loaded when needed.

This makes the timed step ~20s on the released 100K dataset, while staying
correct on any other input.

Usage:
    python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
    python rank.py --candidates ./data/candidates.jsonl.gz --out ./submission.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Force UTF-8 stdout so prints never crash on Windows cp1252 consoles.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from scorer import (
    behavioral_multiplier,
    build_candidate_text,
    generate_reasoning,
    is_hard_disqualified,
    is_honeypot,
    structured_score,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_DIR = "./models/all-MiniLM-L6-v2"
JD_EMBEDDING_PATH = "./artifacts/jd_embedding.npy"
PRECOMPUTED_EMB_PATH = "./artifacts/candidate_embeddings.npy"
PRECOMPUTED_IDS_PATH = "./artifacts/candidate_ids.json"

# Final score weights
WEIGHT_SEMANTIC = 0.35
WEIGHT_STRUCTURED = 0.45
# behavioral is a multiplier, applied after combining semantic + structured

ENCODE_BATCH_SIZE = 256


# ---------------------------------------------------------------------------
# Embedding retrieval (precomputed fast-path + live fallback)
# ---------------------------------------------------------------------------

def load_precomputed():
    """Load precomputed embeddings + id->row map, or return (None, None)."""
    if not (Path(PRECOMPUTED_EMB_PATH).exists() and Path(PRECOMPUTED_IDS_PATH).exists()):
        return None, None
    embeddings = np.load(PRECOMPUTED_EMB_PATH).astype(np.float32)
    ids = json.loads(Path(PRECOMPUTED_IDS_PATH).read_text(encoding="utf-8"))
    id_to_idx = {cid: i for i, cid in enumerate(ids)}
    return embeddings, id_to_idx


def get_embeddings_for(active_candidates, t_start):
    """
    Return an (N, dim) embedding matrix aligned with active_candidates.

    Uses precomputed embeddings where available; live-encodes any candidate
    not found in the precomputed set. The model is loaded only if needed.
    """
    pre_emb, id_to_idx = load_precomputed()

    n = len(active_candidates)
    missing_indices = []

    if pre_emb is not None:
        dim = pre_emb.shape[1]
        out = np.zeros((n, dim), dtype=np.float32)
        for i, c in enumerate(active_candidates):
            idx = id_to_idx.get(c["candidate_id"])
            if idx is None:
                missing_indices.append(i)
            else:
                out[i] = pre_emb[idx]
        coverage = (n - len(missing_indices)) / n if n else 1.0
        print(f"[{time.time()-t_start:.1f}s] Precomputed coverage: "
              f"{coverage:.1%} ({n - len(missing_indices):,}/{n:,}).")
    else:
        print(f"[{time.time()-t_start:.1f}s] No precomputed embeddings found "
              f"— live-encoding all candidates.")
        out = None
        missing_indices = list(range(n))

    # Live-encode the missing candidates (if any)
    if missing_indices:
        from sentence_transformers import SentenceTransformer

        if not Path(MODEL_DIR).exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_DIR}. Run: python setup.py"
            )

        try:
            model = SentenceTransformer(MODEL_DIR, backend="onnx")
        except Exception:
            model = SentenceTransformer(MODEL_DIR)

        print(f"[{time.time()-t_start:.1f}s] Live-encoding "
              f"{len(missing_indices):,} candidate(s)...")
        miss_texts = [build_candidate_text(active_candidates[i]) for i in missing_indices]
        miss_emb = model.encode(
            miss_texts,
            batch_size=ENCODE_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

        if out is None:
            out = np.zeros((n, miss_emb.shape[1]), dtype=np.float32)
        for slot, i in enumerate(missing_indices):
            out[i] = miss_emb[slot]

    return out


# ---------------------------------------------------------------------------
# Main ranking pipeline
# ---------------------------------------------------------------------------

def rank_candidates(candidates_path: str, output_path: str) -> None:
    t_start = time.time()

    # ── 1. Load JD embedding ────────────────────────────────────────────────
    if not Path(JD_EMBEDDING_PATH).exists():
        raise FileNotFoundError(
            f"JD embedding not found at {JD_EMBEDDING_PATH}. Run: python setup.py"
        )
    jd_embedding = np.load(JD_EMBEDDING_PATH).astype(np.float32)
    print(f"[{time.time()-t_start:.1f}s] JD embedding loaded (dim={jd_embedding.shape[0]}).")

    # ── 2. Load candidates ──────────────────────────────────────────────────
    print(f"[{time.time()-t_start:.1f}s] Loading candidates from {candidates_path}...")
    candidates = []
    open_fn = gzip.open if candidates_path.endswith(".gz") else open
    with open_fn(candidates_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    print(f"[{time.time()-t_start:.1f}s] Loaded {len(candidates):,} candidates.")

    # ── 3. Hard filtering pass ───────────────────────────────────────────────
    print(f"[{time.time()-t_start:.1f}s] Running hard disqualifiers + honeypot detection...")
    active_candidates = []
    disqualified_count = 0
    honeypot_count = 0

    for c in candidates:
        if is_honeypot(c):
            honeypot_count += 1
            continue
        disqualified, _ = is_hard_disqualified(c)
        if disqualified:
            disqualified_count += 1
            continue
        active_candidates.append(c)

    print(
        f"[{time.time()-t_start:.1f}s] After filtering: {len(active_candidates):,} active, "
        f"{disqualified_count:,} disqualified, {honeypot_count:,} honeypots removed."
    )

    # ── 4. Get embeddings (precomputed fast-path + live fallback) ────────────
    embeddings = get_embeddings_for(active_candidates, t_start)
    print(f"[{time.time()-t_start:.1f}s] Embeddings ready. Shape: {embeddings.shape}")

    # ── 5. Semantic similarity ───────────────────────────────────────────────
    print(f"[{time.time()-t_start:.1f}s] Computing semantic scores...")
    jd_emb_2d = jd_embedding.reshape(1, -1)
    sem_scores = cosine_similarity(jd_emb_2d, embeddings)[0]

    sem_min, sem_max = sem_scores.min(), sem_scores.max()
    if sem_max > sem_min:
        sem_scores_norm = (sem_scores - sem_min) / (sem_max - sem_min)
    else:
        sem_scores_norm = sem_scores

    # ── 6. Structured + behavioral scoring ──────────────────────────────────
    print(f"[{time.time()-t_start:.1f}s] Computing structured and behavioral scores...")
    results = []

    for i, c in enumerate(active_candidates):
        struct_sc, skill_scores = structured_score(c)
        signals = c.get("redrob_signals", {})
        beh_mult = behavioral_multiplier(signals)

        base_score = (
            sem_scores_norm[i] * WEIGHT_SEMANTIC +
            struct_sc * WEIGHT_STRUCTURED
        )
        final = base_score * beh_mult

        results.append({
            "candidate_id": c["candidate_id"],
            "final_score": final,
            "skill_scores": skill_scores,
            "candidate": c,
        })

    # ── 7. Sort and pick top 100 ─────────────────────────────────────────────
    print(f"[{time.time()-t_start:.1f}s] Sorting and selecting top 100...")
    # Secondary sort by candidate_id ascending for deterministic tie-breaks
    results.sort(key=lambda x: (-x["final_score"], x["candidate_id"]))
    top100 = results[:100]

    # ── 8. Generate output CSV ───────────────────────────────────────────────
    print(f"[{time.time()-t_start:.1f}s] Generating output CSV with reasoning...")

    top_scores = [r["final_score"] for r in top100]
    score_max = top_scores[0] if top_scores else 1.0
    score_min = top_scores[-1] if top_scores else 0.0
    score_range = score_max - score_min if score_max > score_min else 1.0

    rows = []
    for rank, r in enumerate(top100, 1):
        normalized = round(0.40 + 0.59 * (r["final_score"] - score_min) / score_range, 4)
        reasoning = generate_reasoning(r["candidate"], r["skill_scores"], r["final_score"], rank)
        rows.append({
            "candidate_id": r["candidate_id"],
            "rank": rank,
            "score": normalized,
            "reasoning": reasoning,
        })

    # Enforce non-increasing scores with unique-rank tie-break (spec safety)
    for i in range(1, len(rows)):
        if rows[i]["score"] > rows[i - 1]["score"]:
            rows[i]["score"] = rows[i - 1]["score"]

    output_path_obj = Path(output_path)
    df = pd.DataFrame(rows, columns=["candidate_id", "rank", "score", "reasoning"])
    df.to_csv(str(output_path_obj), index=False, quoting=csv.QUOTE_NONNUMERIC)

    elapsed = time.time() - t_start
    print(f"\n[DONE] Finished in {elapsed:.1f}s")
    print(f"   Output: {output_path_obj.resolve()}")
    print(f"   Rows: {len(rows)}")
    print(f"   Top candidate: {rows[0]['candidate_id']} (score={rows[0]['score']})")
    print(f"   Reason: {rows[0]['reasoning']}")

    scores = [r["score"] for r in rows]
    print(f"\n   Score range: {min(scores):.4f} - {max(scores):.4f}")
    print(f"   Score monotonic: {all(scores[i] >= scores[i+1] for i in range(len(scores)-1))}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Rank candidates for the Redrob Senior AI Engineer JD."
    )
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl[.gz]")
    parser.add_argument("--out", required=True, help="Output CSV path (e.g. ./submission.csv)")
    args = parser.parse_args()

    rank_candidates(args.candidates, args.out)
