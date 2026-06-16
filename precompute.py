"""
precompute.py — Offline pre-computation of candidate embeddings.

This runs ONCE on your machine. It is NOT time-limited (the hackathon spec
explicitly allows pre-computation that exceeds the 5-minute window).

It embeds all candidates in the dataset and saves:
  - artifacts/candidate_embeddings.npy   (float16, ~77MB for 100K — fits GitHub)
  - artifacts/candidate_ids.json         (ordered list of candidate_id)

rank.py then loads these instead of encoding live, turning the timed step
from ~18 minutes into ~20 seconds.

Usage:
    python precompute.py --candidates ./data/candidates.jsonl
    python precompute.py --candidates ./data/candidates.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from scorer import build_candidate_text

# Force UTF-8 stdout so prints never crash on Windows cp1252 consoles.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

MODEL_DIR = "./models/all-MiniLM-L6-v2"
ARTIFACTS_DIR = Path("./artifacts")
ENCODE_BATCH_SIZE = 256


def load_model() -> SentenceTransformer:
    """Load model, preferring the faster ONNX backend if available."""
    if not Path(MODEL_DIR).exists():
        raise FileNotFoundError(f"Model not found at {MODEL_DIR}. Run: python setup.py")

    # Try ONNX backend first (2-3x faster on CPU). Fall back to default torch.
    try:
        model = SentenceTransformer(MODEL_DIR, backend="onnx")
        print("Using ONNX backend (faster CPU inference).")
    except Exception as e:
        print(f"ONNX backend unavailable ({e}); using default torch backend.")
        model = SentenceTransformer(MODEL_DIR)
    return model


def main():
    parser = argparse.ArgumentParser(description="Pre-compute candidate embeddings offline.")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl[.gz]")
    parser.add_argument("--batch-size", type=int, default=ENCODE_BATCH_SIZE)
    args = parser.parse_args()

    t0 = time.time()
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    # ── Load candidates ──────────────────────────────────────────────────────
    print(f"[{time.time()-t0:.1f}s] Loading candidates from {args.candidates}...")
    candidates = []
    open_fn = gzip.open if args.candidates.endswith(".gz") else open
    with open_fn(args.candidates, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    print(f"[{time.time()-t0:.1f}s] Loaded {len(candidates):,} candidates.")

    # ── Build texts ──────────────────────────────────────────────────────────
    print(f"[{time.time()-t0:.1f}s] Building candidate texts...")
    candidate_ids = [c["candidate_id"] for c in candidates]
    texts = [build_candidate_text(c) for c in candidates]

    # ── Load model and encode ────────────────────────────────────────────────
    print(f"[{time.time()-t0:.1f}s] Loading model...")
    model = load_model()

    print(f"[{time.time()-t0:.1f}s] Encoding {len(texts):,} candidates (batch={args.batch_size})...")
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    print(f"[{time.time()-t0:.1f}s] Encoding done. Shape: {embeddings.shape}")

    # ── Save as float16 to keep the file under GitHub's 100MB limit ──────────
    embeddings_f16 = embeddings.astype(np.float16)
    emb_path = ARTIFACTS_DIR / "candidate_embeddings.npy"
    np.save(str(emb_path), embeddings_f16)

    ids_path = ARTIFACTS_DIR / "candidate_ids.json"
    ids_path.write_text(json.dumps(candidate_ids), encoding="utf-8")

    size_mb = emb_path.stat().st_size / 1e6
    print(f"\n[DONE] Pre-computation complete in {time.time()-t0:.1f}s")
    print(f"   Embeddings: {emb_path}  ({size_mb:.1f} MB, dtype=float16)")
    print(f"   IDs:        {ids_path}  ({len(candidate_ids):,} ids)")
    if size_mb > 95:
        print(f"\n   [WARN] File is {size_mb:.0f}MB - close to GitHub's 100MB limit.")
        print("     Consider Git LFS: git lfs track 'artifacts/candidate_embeddings.npy'")
    else:
        print(f"\n   File fits under GitHub's 100MB limit - commit directly.")


if __name__ == "__main__":
    main()
