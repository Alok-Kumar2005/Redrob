# Redrob Hackathon — Intelligent Candidate Discovery & Ranking

A hybrid candidate ranking system that scores 100,000 candidates against the
**Senior AI Engineer — Founding Team** job description the way a great recruiter would:
not by keyword matching, but by understanding who actually fits.

---
## Use App
https://huggingface.co/spaces/oreo8090/redrob-ranker

---

## Architecture

```
candidates.jsonl (100K)
        │
        ▼
┌─────────────────────────────┐
│  1. Hard Disqualifiers       │  → score = 0, removed from pool
│  • Consulting-only careers   │    (Wipro/TCS/Infosys entire career)
│  • Keyword stuffers          │    (AI skills + non-technical titles)
│  • Honeypots                 │    (impossible profile data)
│  • Wrong domain              │    (CV/speech with no NLP/IR)
└─────────────────────────────┘
        │ ~60-70% of pool passes
        ▼
┌─────────────────────────────┐
│  2. Semantic Score (35%)     │  all-MiniLM-L6-v2, local ONNX
│     cosine_sim(candidate,    │  pre-computed JD embedding
│     pre-computed JD emb)     │
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│  3. Structured Score (45%)   │  Rule-based, no ML
│  • Career quality      30%  │  product company, AI titles, production deploys
│  • Must-have skills    30%  │  embeddings, vector DB, Python, ranking eval
│  • Experience band     15%  │  ideal: 5-9 yrs
│  • Nice-to-have        10%  │  LoRA, fine-tuning, LTR, open-source
│  • Location            10%  │  India + Pune/Noida/Mumbai/Hyderabad/Delhi
│  • Education            5%  │  tier bonus + CS/ML field
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│  4. Behavioral Multiplier   │  Multiplicative — compounds down dead profiles
│  • Recency                  │  6+ months inactive → ×0.30
│  • Open to work             │  closed → ×0.70
│  • Recruiter response rate  │  0.40 + 0.60×RRR floor
│  • Interview completion     │  0.50 + 0.50×ICR floor
│  • Notice period            │  >90d → ×0.80; ≤30d → ×1.08
│  • GitHub activity          │  -1 (no GitHub) → ×0.88; ≥70 → ×1.12
└─────────────────────────────┘
        │
        ▼
   Top 100 + reasoning
```

**Key design insight:** Behavioral multiplier is *multiplicative*, not additive.
A 6-month-inactive profile with 5% recruiter response rate gets multiplied to near-zero
regardless of how good their skills are — because they're not actually hirable.

---

## Setup (run once — needs internet)

```bash
# Install uv (if not already)
pip install uv

# Create virtual environment and install dependencies
uv venv
uv pip install -r requirements.txt

# Download model + pre-compute JD embedding
python setup.py

# Optional: use Groq to enrich the JD embedding text (recommended)
python setup.py --groq-key YOUR_GROQ_API_KEY
# Or: set GROQ_API_KEY env variable and just run python setup.py
```

After setup you'll have:
- `models/all-MiniLM-L6-v2/` — local model, no network needed at ranking time
- `artifacts/jd_embedding.npy` — pre-computed JD embedding
- `artifacts/jd_text.txt` — the JD text used for embedding (inspect/verify)

---

## Ranking (timed step — CPU only, no network, ≤5 min)

```bash
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
```

Also works with gzipped input:
```bash
python rank.py --candidates ./data/candidates.jsonl.gz --out ./submission.csv
```

**Typical runtime:** ~2-3 minutes for 100K candidates on a modern CPU (8 cores, 16GB RAM).

---

## Validate before submitting

```bash
python validate_submission.py submission.csv
```

---

## Run Streamlit demo locally

```bash
streamlit run app.py
```

Upload a small `candidates.jsonl` (≤100 rows) and see ranked results instantly.

---

## Project structure

```
Redrob/
├── rank.py                    # THE submission script (timed, no network)
├── setup.py                   # One-time setup: download model + JD embedding
├── scorer.py                  # All scoring logic (imported by rank.py + app.py)
├── app.py                     # Streamlit sandbox demo
├── validate_submission.py     # Format validator (from hackathon bundle)
├── models/
│   └── all-MiniLM-L6-v2/     # Committed — no network needed at ranking time
├── artifacts/
│   ├── jd_embedding.npy       # Pre-computed JD embedding (committed)
│   └── jd_text.txt            # JD text used for embedding (committed)
├── data/                      # NOT committed — place candidates.jsonl here
├── requirements.txt
├── pyproject.toml
├── submission_metadata.yaml
└── README.md
```

---

## Trap avoidance

| Trap | How we avoid it |
|------|----------------|
| Keyword stuffers | Hard disqualify: ALL career titles non-technical → score = 0 |
| Consulting-only | Hard disqualify: entire career at Wipro/TCS/etc. → score = 0 |
| Honeypots | Check impossible dates, expert+0months, overlapping current jobs |
| Behaviorally dead | Multiplicative behavioral penalty compounds to near-zero |
| Plain-language Tier 5s | Semantic embedding on career *descriptions*, not just skills list |

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| sentence-transformers | 3.3.1 | Local embedding model |
| numpy | 1.26.4 | Embedding operations |
| pandas | 2.2.2 | CSV output |
| scikit-learn | 1.5.1 | cosine_similarity |
| streamlit | 1.37.1 | HF Spaces demo |
| langchain-groq | 0.2.0 | Offline JD enrichment only |
| python-dateutil | 2.9.0 | Date parsing |
