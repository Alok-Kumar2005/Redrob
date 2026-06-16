---
title: Redrob Candidate Ranker
emoji: 🤖
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 8501
pinned: false
license: mit
---

# Redrob Candidate Ranker — Sandbox Demo

Hybrid candidate ranking system for the Redrob Intelligent Candidate Discovery
& Ranking Challenge.

Upload a small `candidates.jsonl` (<=100 candidates) and the app ranks them
against the **Senior AI Engineer — Founding Team** job description using:

1. **Hard disqualifiers** — consulting-only careers, keyword stuffers, honeypots
2. **Hybrid scoring** — 35% semantic similarity + 45% structured rules
3. **Behavioral multiplier** — recency, response rate, availability

This sandbox mirrors the hackathon compute constraints: CPU only, no external
API calls, local model inference. The embedding model is downloaded on first
launch. Full repo and methodology are in the linked GitHub repository.
