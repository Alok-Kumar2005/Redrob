"""
setup.py — One-time setup script.

Run this BEFORE rank.py. Needs internet access.
Downloads the sentence-transformer model and pre-computes the JD embedding.

Usage:
    python setup.py
    python setup.py --groq-key YOUR_GROQ_API_KEY   # optional: uses Groq to enrich JD text
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# Force UTF-8 stdout so prints never crash on Windows cp1252 consoles.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---------------------------------------------------------------------------
# JD text — synthesized "ideal candidate" description
#
# This is NOT the raw JD copy-pasted. It's a dense representation of what
# the JD *means*, written to maximize embedding similarity with good candidates.
# Groq (optional) can enrich this further.
# ---------------------------------------------------------------------------

BASE_JD_TEXT = """
Senior AI Engineer founding team. 5 to 9 years total experience.
Applied machine learning at product companies, not consulting firms.

Core requirements:
Production embeddings-based retrieval systems. sentence-transformers, OpenAI embeddings,
BGE, E5 models. Embedding drift, index refresh, retrieval quality regression in production.

Vector databases and hybrid search infrastructure. Pinecone, Weaviate, Qdrant, Milvus,
FAISS, OpenSearch, Elasticsearch. Operational vector database experience at scale.

Strong Python engineering. Production code quality. Code reviews. System design.

Evaluation frameworks for ranking systems. NDCG, MRR, MAP, Mean Average Precision,
Mean Reciprocal Rank. Offline benchmarks, online A/B testing, recruiter feedback loops.
Offline to online correlation for ranking quality.

Preferred additional experience:
LLM fine-tuning. LoRA, QLoRA, PEFT, RLHF. Learning-to-rank models. XGBoost ranking.
Neural learning to rank. HR technology, recruiting technology, talent intelligence.
Distributed systems, large-scale inference optimization. Open source AI ML contributions.

Role context:
Hybrid retrieval system. BM25 plus dense retrieval. Re-ranking with cross-encoders.
Candidate job description matching at scale. Semantic search for talent. RAG systems.
MLOps, model serving, recommendation systems. Shipped ranking search recommendation
to real users at meaningful scale. Startup product company experience.

NOT a fit:
Consulting only career. TCS Wipro Infosys Accenture Cognizant Capgemini.
Pure research academic roles without production deployment.
Computer vision speech recognition robotics without NLP information retrieval.
Recent LangChain tutorial projects without pre-LLM ML experience.
Marketing manager operations manager non-technical career with AI keyword stuffing.
"""


def enrich_jd_with_groq(base_text: str, groq_key: str) -> str:
    """
    Use Groq (offline step, no constraint) to generate a richer ideal-candidate
    description. Result is saved to artifacts/ and used for embedding.
    """
    try:
        from langchain_groq import ChatGroq
        from langchain_core.messages import HumanMessage, SystemMessage

        print("Using Groq to enrich JD embedding text...")

        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=groq_key,
            temperature=0.1,
            max_tokens=1500,
        )

        messages = [
            SystemMessage(content=(
                "You are an expert technical recruiter and ML engineer. "
                "Your task is to expand a job description into a dense, rich text "
                "that describes the IDEAL candidate for semantic embedding. "
                "Include synonyms, related technologies, and implicit requirements. "
                "Write in plain descriptive text, not bullet points. ~400 words."
            )),
            HumanMessage(content=f"Expand this into an ideal candidate description:\n\n{base_text}"),
        ]

        response = llm.invoke(messages)
        enriched = base_text + "\n\n" + response.content
        print(f"Groq enrichment added {len(response.content)} characters.")
        return enriched

    except ImportError:
        print("langchain-groq not installed, skipping enrichment.")
        return base_text
    except Exception as e:
        print(f"Groq enrichment failed ({e}), using base JD text.")
        return base_text


def main():
    parser = argparse.ArgumentParser(description="One-time setup: download model + compute JD embedding")
    parser.add_argument("--groq-key", default=None, help="Groq API key for JD text enrichment (optional)")
    parser.add_argument("--model-name", default="all-MiniLM-L6-v2", help="Sentence transformer model name")
    parser.add_argument("--model-dir", default="./models", help="Directory to save model")
    parser.add_argument("--artifacts-dir", default="./artifacts", help="Directory to save artifacts")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    artifacts_dir = Path(args.artifacts_dir)
    model_dir.mkdir(exist_ok=True)
    artifacts_dir.mkdir(exist_ok=True)

    model_save_path = model_dir / args.model_name

    # ── 1. Download and save model locally ──────────────────────────────────
    if model_save_path.exists():
        print(f"Model already exists at {model_save_path}, skipping download.")
    else:
        print(f"Downloading {args.model_name}...")
        model = SentenceTransformer(args.model_name)
        model.save(str(model_save_path))
        print(f"Model saved to {model_save_path}")

    # ── 2. Load model from local path ───────────────────────────────────────
    print(f"Loading model from {model_save_path}...")
    model = SentenceTransformer(str(model_save_path))

    # ── 3. Optionally enrich JD text via Groq ───────────────────────────────
    groq_key = args.groq_key or os.environ.get("GROQ_API_KEY")
    if groq_key:
        jd_text = enrich_jd_with_groq(BASE_JD_TEXT, groq_key)
    else:
        jd_text = BASE_JD_TEXT
        print("No Groq key provided — using base JD text.")

    # Save JD text for inspection
    jd_text_path = artifacts_dir / "jd_text.txt"
    jd_text_path.write_text(jd_text, encoding="utf-8")
    print(f"JD text saved to {jd_text_path}")

    # ── 4. Compute and save JD embedding ────────────────────────────────────
    print("Computing JD embedding...")
    jd_embedding = model.encode(
        [jd_text],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]

    embedding_path = artifacts_dir / "jd_embedding.npy"
    np.save(str(embedding_path), jd_embedding)
    print(f"JD embedding saved to {embedding_path} (shape: {jd_embedding.shape})")

    # ── 5. Save model info ───────────────────────────────────────────────────
    info = {
        "model_name": args.model_name,
        "model_path": str(model_save_path),
        "embedding_dim": int(jd_embedding.shape[0]),
        "jd_text_length": len(jd_text),
        "groq_enriched": groq_key is not None,
    }
    info_path = artifacts_dir / "setup_info.json"
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Setup info saved to {info_path}")

    print("\n[DONE] Setup complete! You can now run:")
    print("   python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv")


if __name__ == "__main__":
    main()
