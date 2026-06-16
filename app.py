"""
app.py — Streamlit demo for HuggingFace Spaces sandbox.

Accepts a small candidates.jsonl upload (≤100 candidates),
runs the full ranking pipeline, and shows ranked results.

Deploy to HuggingFace Spaces:
  - Runtime: CPU basic (free)
  - SDK: Streamlit
"""

from __future__ import annotations

import csv
import io
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from scorer import (
    behavioral_multiplier,
    generate_reasoning,
    is_hard_disqualified,
    is_honeypot,
    structured_score,
    build_candidate_text,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Redrob Candidate Ranker",
    page_icon="🤖",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Load model + JD embedding (cached — only loads once per session)
# ---------------------------------------------------------------------------

MODEL_DIR = "./models/all-MiniLM-L6-v2"
JD_EMBEDDING_PATH = "./artifacts/jd_embedding.npy"


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if Path(MODEL_DIR).exists():
        return SentenceTransformer(MODEL_DIR)
    # Fallback: download if not present (Spaces has network).
    model = SentenceTransformer("all-MiniLM-L6-v2")
    # Saving is best-effort — the working dir may be read-only in a container.
    try:
        model.save(MODEL_DIR)
    except Exception:
        pass
    return model


@st.cache_data(show_spinner="Loading JD embedding...")
def load_jd_embedding():
    if Path(JD_EMBEDDING_PATH).exists():
        return np.load(JD_EMBEDDING_PATH)
    # Compute on the fly if missing.
    from setup import BASE_JD_TEXT
    model = load_model()
    emb = model.encode([BASE_JD_TEXT], normalize_embeddings=True)[0]
    try:
        Path("./artifacts").mkdir(exist_ok=True)
        np.save(JD_EMBEDDING_PATH, emb)
    except Exception:
        pass
    return emb


# ---------------------------------------------------------------------------
# Scoring pipeline
# ---------------------------------------------------------------------------

def run_pipeline(candidates: list[dict]) -> pd.DataFrame:
    model = load_model()
    jd_embedding = load_jd_embedding()

    active, disqualified, honeypots = [], [], []

    for c in candidates:
        if is_honeypot(c):
            honeypots.append(c["candidate_id"])
            continue
        dq, reason = is_hard_disqualified(c)
        if dq:
            disqualified.append((c["candidate_id"], reason))
            continue
        active.append(c)

    if not active:
        return pd.DataFrame(), disqualified, honeypots

    texts = [build_candidate_text(c) for c in active]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    sem_scores = cosine_similarity(jd_embedding.reshape(1, -1), embeddings)[0]
    sem_min, sem_max = sem_scores.min(), sem_scores.max()
    if sem_max > sem_min:
        sem_scores_norm = (sem_scores - sem_min) / (sem_max - sem_min)
    else:
        sem_scores_norm = sem_scores

    results = []
    for i, c in enumerate(active):
        struct_sc, skill_scores = structured_score(c)
        beh_mult = behavioral_multiplier(c.get("redrob_signals", {}))
        base = sem_scores_norm[i] * 0.35 + struct_sc * 0.45
        final = base * beh_mult

        results.append({
            "candidate_id": c["candidate_id"],
            "final_score": final,
            "semantic": round(float(sem_scores_norm[i]), 4),
            "structured": round(struct_sc, 4),
            "behavioral": round(beh_mult, 4),
            "skill_scores": skill_scores,
            "candidate": c,
        })

    results.sort(key=lambda x: x["final_score"], reverse=True)

    top_n = min(100, len(results))
    top = results[:top_n]
    score_max = top[0]["final_score"]
    score_min = top[-1]["final_score"]
    score_range = score_max - score_min if score_max > score_min else 1.0

    rows = []
    for rank, r in enumerate(top, 1):
        normalized = round(0.40 + 0.59 * (r["final_score"] - score_min) / score_range, 4)
        c = r["candidate"]
        p = c["profile"]
        sig = c.get("redrob_signals", {})

        reasoning = generate_reasoning(c, r["skill_scores"], r["final_score"], rank)

        rows.append({
            "rank": rank,
            "candidate_id": r["candidate_id"],
            "score": normalized,
            "name": p.get("anonymized_name", ""),
            "title": p.get("current_title", ""),
            "company": p.get("current_company", ""),
            "yoe": p.get("years_of_experience", 0),
            "location": p.get("location", ""),
            "last_active": sig.get("last_active_date", ""),
            "response_rate": sig.get("recruiter_response_rate", 0),
            "open_to_work": sig.get("open_to_work_flag", False),
            "semantic": r["semantic"],
            "structured": r["structured"],
            "behavioral_mult": r["behavioral"],
            "reasoning": reasoning,
        })

    return pd.DataFrame(rows), disqualified, honeypots


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert ranked df to submission-format CSV bytes."""
    sub_df = df[["candidate_id", "rank", "score", "reasoning"]].copy()
    buf = io.StringIO()
    sub_df.to_csv(buf, index=False, quoting=csv.QUOTE_NONNUMERIC)
    return buf.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title("🤖 Redrob Candidate Ranker")
st.markdown(
    "Upload a `candidates.jsonl` file (≤100 candidates) to rank them against the "
    "**Senior AI Engineer — Founding Team** job description."
)

st.info(
    "**Compute constraints demo:** This sandbox mirrors the hackathon constraints — "
    "CPU only, no external API calls, local model inference only.",
    icon="ℹ️",
)

# File upload
uploaded = st.file_uploader(
    "Upload candidates.jsonl",
    type=["jsonl", "json"],
    help="JSONL file — one candidate JSON object per line.",
)

# Or use sample data
use_sample = st.checkbox("Use built-in sample (first 10 candidates from schema)")

if uploaded or use_sample:
    with st.spinner("Parsing candidates..."):
        if uploaded:
            content = uploaded.read().decode("utf-8")
            candidates = []
            for line in content.splitlines():
                line = line.strip()
                if line:
                    try:
                        candidates.append(json.loads(line))
                    except json.JSONDecodeError:
                        st.warning(f"Skipping invalid JSON line.")
        else:
            # Minimal sample for demo
            candidates = []
            sample_path = Path("./data/sample_candidates.json")
            if sample_path.exists():
                with open(sample_path) as f:
                    candidates = json.load(f)[:10]

    if not candidates:
        st.error("No valid candidates found in the uploaded file.")
    elif len(candidates) > 100:
        st.warning(f"Found {len(candidates)} candidates — trimming to first 100 for demo.")
        candidates = candidates[:100]
    else:
        st.success(f"Loaded {len(candidates)} candidates.")

    if st.button("🚀 Run Ranking", type="primary"):
        t0 = time.time()

        with st.spinner(f"Ranking {len(candidates)} candidates..."):
            result_df, disqualified, honeypots = run_pipeline(candidates)

        elapsed = time.time() - t0

        if result_df.empty:
            st.error("No candidates passed the hard disqualifier filters.")
        else:
            st.success(f"Ranked {len(result_df)} candidates in {elapsed:.1f}s")

            # Stats row
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Ranked", len(result_df))
            col2.metric("Disqualified", len(disqualified))
            col3.metric("Honeypots", len(honeypots))
            col4.metric("Time", f"{elapsed:.1f}s")

            # Top 10 table
            st.subheader("🏆 Top Candidates")
            display_cols = [
                "rank", "candidate_id", "score", "name", "title",
                "company", "yoe", "location", "last_active",
                "response_rate", "open_to_work", "reasoning",
            ]
            st.dataframe(
                result_df[display_cols].head(20),
                use_container_width=True,
                hide_index=True,
            )

            # Score breakdown
            st.subheader("📊 Score Breakdown (top 20)")
            breakdown_cols = ["rank", "candidate_id", "score", "semantic", "structured", "behavioral_mult"]
            st.dataframe(
                result_df[breakdown_cols].head(20),
                use_container_width=True,
                hide_index=True,
            )

            # Disqualified
            if disqualified:
                with st.expander(f"🚫 Disqualified candidates ({len(disqualified)})"):
                    dq_df = pd.DataFrame(disqualified, columns=["candidate_id", "reason"])
                    st.dataframe(dq_df, use_container_width=True, hide_index=True)

            if honeypots:
                with st.expander(f"🍯 Honeypots detected ({len(honeypots)})"):
                    st.write(honeypots)

            # Download CSV
            st.subheader("⬇️ Download Submission CSV")
            csv_bytes = to_csv_bytes(result_df)
            st.download_button(
                label="Download submission.csv",
                data=csv_bytes,
                file_name="submission.csv",
                mime="text/csv",
            )

else:
    st.markdown("---")
    st.markdown("### How it works")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**1. Hard Filtering**\nEliminate consulting-only, keyword stuffers, honeypots")
    with col2:
        st.markdown("**2. Hybrid Scoring**\n35% semantic + 45% structured rules")
    with col3:
        st.markdown("**3. Behavioral Multiplier**\nRecency, response rate, availability compound")
