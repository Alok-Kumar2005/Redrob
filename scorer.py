"""
scorer.py — All scoring logic for the Redrob candidate ranker.

Kept separate from rank.py so it can be imported by both rank.py and app.py.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CONSULTING_FIRMS: set[str] = {
    "wipro", "tcs", "tata consultancy services", "infosys", "accenture",
    "cognizant", "capgemini", "hcl", "hcl technologies", "tech mahindra",
    "mphasis", "hexaware", "l&t infotech", "ltimindtree", "niit technologies",
    "patni", "mastech", "igate", "syntel", "kpit",
}

NON_TECHNICAL_TITLES: set[str] = {
    "marketing manager", "operations manager", "hr manager", "human resources",
    "brand manager", "content writer", "content manager", "seo manager",
    "social media manager", "sales manager", "account manager",
    "business development", "customer support", "customer success",
    "project coordinator", "office manager", "admin", "administrator",
    "supply chain", "procurement", "logistics", "finance manager",
    "accountant", "chartered accountant", "mechanical engineer",
    "civil engineer", "electrical engineer", "production engineer",
    "quality engineer", "design engineer",
}

# Skills that map to "has embeddings/retrieval experience"
EMBEDDING_SKILLS: set[str] = {
    "faiss", "milvus", "qdrant", "pinecone", "weaviate", "opensearch",
    "elasticsearch", "vector search", "vector database", "vector db",
    "dense retrieval", "semantic search", "sentence transformers",
    "sentence-transformers", "bi-encoder", "cross-encoder",
    "approximate nearest neighbor", "ann", "hnsw",
    "openai embeddings", "bge", "e5", "embedding", "embeddings",
    "text embeddings", "retrieval augmented", "rag",
}

VECTOR_DB_SKILLS: set[str] = {
    "faiss", "milvus", "qdrant", "pinecone", "weaviate", "opensearch",
    "elasticsearch", "chroma", "pgvector", "redis vector", "vespa",
    "vector database", "vector store", "vector index",
}

RANKING_EVAL_SKILLS: set[str] = {
    "ndcg", "mrr", "map", "mean average precision", "mean reciprocal rank",
    "ranking evaluation", "information retrieval", "ir evaluation",
    "offline evaluation", "a/b testing", "ab testing", "learning to rank",
    "ltr", "reranking", "re-ranking", "reranker",
}

PYTHON_SKILLS: set[str] = {
    "python", "pyspark", "pytorch", "tensorflow", "scikit-learn",
    "sklearn", "numpy", "pandas", "fastapi", "flask", "django",
}

NICE_TO_HAVE_SKILLS: set[str] = {
    "lora", "qlora", "peft", "fine-tuning", "fine tuning", "finetuning",
    "llm fine-tuning", "rlhf", "learning to rank", "xgboost ranking",
    "distributed systems", "inference optimization", "triton",
    "tensorrt", "onnx", "open source", "github contributions",
    "hr tech", "recruiting tech", "marketplace",
}

DISQUALIFYING_DOMAINS: set[str] = {
    # Primary domain keywords that indicate CV/speech/robotics WITHOUT NLP
    "computer vision", "object detection", "image segmentation",
    "speech recognition", "automatic speech recognition", "asr",
    "text to speech", "tts", "robotics", "ros", "slam",
    "autonomous driving", "self-driving",
}

NLP_IR_KEYWORDS: set[str] = {
    "nlp", "natural language processing", "information retrieval",
    "text mining", "text classification", "named entity recognition",
    "ner", "question answering", "qa", "search", "ranking",
    "retrieval", "recommendation", "language model", "llm",
    "bert", "gpt", "transformer", "embedding",
}

TARGET_LOCATIONS: set[str] = {
    "pune", "noida", "mumbai", "delhi", "gurugram", "gurgaon",
    "hyderabad", "bengaluru", "bangalore", "ncr", "delhi ncr",
}

REFERENCE_DATE = date(2026, 6, 16)  # hackathon current date


# ---------------------------------------------------------------------------
# Candidate text builder (shared by rank.py and app.py)
# ---------------------------------------------------------------------------

def build_candidate_text(candidate: dict[str, Any]) -> str:
    """
    Build a rich text representation for embedding.
    Uses career descriptions heavily — this is where plain-language Tier 5s live.
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    education = candidate.get("education", [])

    parts = []

    headline = profile.get("headline", "")
    summary = profile.get("summary", "")
    if headline:
        parts.append(headline)
    if summary:
        parts.append(summary)

    for job in career:
        title = job.get("title", "")
        company = job.get("company", "")
        industry = job.get("industry", "")
        desc = job.get("description", "")
        if title or desc:
            parts.append(f"{title} at {company} ({industry}): {desc}")

    skill_parts = []
    for s in skills:
        name = s.get("name", "")
        prof = s.get("proficiency", "")
        if name:
            skill_parts.append(f"{name} ({prof})" if prof else name)
    if skill_parts:
        parts.append("Skills: " + ", ".join(skill_parts))

    for edu in education:
        degree = edu.get("degree", "")
        field = edu.get("field_of_study", "")
        institution = edu.get("institution", "")
        if degree or field:
            parts.append(f"Education: {degree} {field} at {institution}")

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Honeypot detection
# ---------------------------------------------------------------------------

def is_honeypot(candidate: dict[str, Any]) -> bool:
    """
    Returns True if the candidate profile contains impossible/fabricated data.
    These are ground-truth tier-0 and must not appear in top 100.
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    education = candidate.get("education", [])
    skills = candidate.get("skills", [])

    # --- Check 1: claimed years_of_experience vs actual career span ----------
    claimed_yoe = profile.get("years_of_experience", 0)
    if career:
        try:
            starts = [
                datetime.strptime(j["start_date"], "%Y-%m-%d").date()
                for j in career
                if j.get("start_date")
            ]
            if starts:
                earliest = min(starts)
                actual_years = (REFERENCE_DATE - earliest).days / 365.25
                # Allow 2-year buffer for education/gaps
                if claimed_yoe > actual_years + 2.5:
                    return True
        except (ValueError, TypeError):
            pass

    # --- Check 2: expert proficiency with 0 months duration ------------------
    expert_zero = sum(
        1 for s in skills
        if s.get("proficiency") == "expert"
        and s.get("duration_months", 0) == 0
    )
    if expert_zero >= 3:
        return True

    # --- Check 3: too many "expert" skills total (unlikely to be real) --------
    expert_count = sum(1 for s in skills if s.get("proficiency") == "expert")
    if expert_count >= 12:
        return True

    # --- Check 4: education timeline impossible -------------------------------
    for edu in education:
        sy = edu.get("start_year", 0)
        ey = edu.get("end_year", 0)
        if sy and ey:
            if ey < sy:
                return True
            if ey - sy > 10:
                return True
            if ey > REFERENCE_DATE.year + 1:
                return True

    # --- Check 5: overlapping current jobs ------------------------------------
    current_jobs = [j for j in career if j.get("is_current")]
    if len(current_jobs) > 1:
        return True

    # --- Check 6: duration_months impossibly large vs dates ------------------
    for job in career:
        try:
            start = datetime.strptime(job["start_date"], "%Y-%m-%d").date()
            end_str = job.get("end_date")
            if end_str:
                end = datetime.strptime(end_str, "%Y-%m-%d").date()
            else:
                end = REFERENCE_DATE
            actual_months = max(0, (end.year - start.year) * 12 + (end.month - start.month))
            stated_months = job.get("duration_months", 0)
            if stated_months > actual_months + 6:  # 6-month buffer
                return True
        except (ValueError, TypeError):
            continue

    return False


# ---------------------------------------------------------------------------
# Hard disqualifiers
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    return text.lower().strip()


def _title_is_nontechnical(title: str) -> bool:
    t = _normalize(title)
    return any(nt in t for nt in NON_TECHNICAL_TITLES)


def _company_is_consulting(company: str) -> bool:
    c = _normalize(company)
    return any(cf in c for cf in CONSULTING_FIRMS)


def is_hard_disqualified(candidate: dict[str, Any]) -> tuple[bool, str]:
    """
    Returns (True, reason) if candidate should be eliminated entirely.
    Returns (False, "") otherwise.
    """
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])

    if not career:
        return True, "no career history"

    companies = [j.get("company", "") for j in career]
    titles = [j.get("title", "") for j in career]
    descriptions = " ".join(j.get("description", "") for j in career).lower()

    # --- Rule 1: Entire career at consulting firms ----------------------------
    if all(_company_is_consulting(c) for c in companies):
        return True, "entire career at IT consulting firms"

    # --- Rule 2: Keyword stuffer — AI skills but non-technical career --------
    all_titles_nontechnical = all(_title_is_nontechnical(t) for t in titles)
    skill_names_lower = {_normalize(s["name"]) for s in skills}
    has_ai_skills = bool(
        skill_names_lower & (EMBEDDING_SKILLS | VECTOR_DB_SKILLS | {"machine learning", "deep learning", "ai"})
    )
    if all_titles_nontechnical and has_ai_skills:
        return True, "keyword stuffer: AI skills with entirely non-technical career"

    # --- Rule 3: Entirely non-technical career (no AI skills either) ---------
    if all_titles_nontechnical:
        return True, "non-technical career history"

    # --- Rule 4: CV/speech/robotics domain with NO NLP/IR exposure -----------
    skill_text = " ".join(skill_names_lower)
    has_disqualifying_domain = any(kw in skill_text or kw in descriptions for kw in DISQUALIFYING_DOMAINS)
    has_nlp_ir = any(kw in skill_text or kw in descriptions for kw in NLP_IR_KEYWORDS)
    # Only disqualify if primary domain is CV/speech AND no NLP/IR at all
    if has_disqualifying_domain and not has_nlp_ir:
        # Check title too
        all_titles_cv_speech = all(
            any(kw in _normalize(t) for kw in {"vision", "speech", "robotic", "autonomous"})
            for t in titles
        )
        if all_titles_cv_speech:
            return True, "CV/speech/robotics domain with no NLP/IR exposure"

    return False, ""


# ---------------------------------------------------------------------------
# Structured feature scoring
# ---------------------------------------------------------------------------

def score_experience_band(yoe: float) -> float:
    """Score years of experience. Ideal band: 5-9 years."""
    if 5 <= yoe <= 9:
        return 1.0
    elif 4 <= yoe < 5 or 9 < yoe <= 11:
        return 0.85
    elif 3 <= yoe < 4 or 11 < yoe <= 13:
        return 0.70
    elif yoe < 3:
        return 0.40
    else:  # > 13 years
        return 0.60


def score_career(candidate: dict[str, Any]) -> float:
    """
    Score career history quality.
    Rewards: product company experience, relevant titles, AI/ML roles at scale.
    """
    career = candidate.get("career_history", [])
    if not career:
        return 0.0

    score = 0.0
    total_weight = 0.0

    # Relevant title keywords (the more senior/relevant the better)
    senior_ai_titles = {
        "senior ai", "lead ai", "principal ai", "staff ai",
        "senior ml", "lead ml", "principal ml", "staff ml",
        "senior machine learning", "lead machine learning",
        "ai engineer", "ml engineer", "machine learning engineer",
        "senior software engineer", "senior engineer",
        "nlp engineer", "research engineer", "applied scientist",
        "data scientist", "applied ml", "applied ai",
    }
    mid_ai_titles = {
        "software engineer", "data engineer", "backend engineer",
        "full stack engineer", "sde", "sde-2", "sde-3",
    }

    product_company_months = 0
    consulting_months = 0
    has_ai_title = False
    has_production_experience = False

    for job in career:
        company = job.get("company", "")
        title = _normalize(job.get("title", ""))
        desc = job.get("description", "").lower()
        duration = job.get("duration_months", 0)
        industry = _normalize(job.get("industry", ""))

        is_consulting = _company_is_consulting(company)

        if is_consulting:
            consulting_months += duration
        else:
            product_company_months += duration

        # Check if this role was AI/ML relevant
        title_is_ai = any(t in title for t in senior_ai_titles | mid_ai_titles)
        if title_is_ai:
            has_ai_title = True

        # Check description for production deployment signals
        production_signals = [
            "deployed", "production", "shipped", "serving", "inference",
            "real users", "live", "a/b test", "scale", "latency",
            "throughput", "monitoring", "mlops",
        ]
        if sum(1 for sig in production_signals if sig in desc) >= 2:
            has_production_experience = True

    total_months = product_company_months + consulting_months

    # Product company ratio
    if total_months > 0:
        product_ratio = product_company_months / total_months
        score += product_ratio * 0.4  # 40% of career score
        total_weight += 0.4

    # AI title bonus
    if has_ai_title:
        score += 0.35
    else:
        score += 0.10
    total_weight += 0.35

    # Production deployment signal
    if has_production_experience:
        score += 0.25
    else:
        score += 0.05
    total_weight += 0.25

    return min(score / total_weight if total_weight > 0 else 0.0, 1.0)


def score_skills(candidate: dict[str, Any]) -> dict[str, float]:
    """
    Score skills across multiple dimensions.
    Returns a dict with individual component scores.
    """
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])

    # Build text corpus from skills + career descriptions for concept matching
    skill_names = {_normalize(s["name"]) for s in skills}
    career_text = " ".join(j.get("description", "") for j in career).lower()
    full_text = " ".join(skill_names) + " " + career_text

    proficiency_weight = {"beginner": 0.25, "intermediate": 0.60, "advanced": 0.85, "expert": 1.0}

    def skill_match_score(target_set: set[str]) -> float:
        """Returns 0-1 based on overlap with target skill set."""
        # Direct name match
        direct_matches = skill_names & target_set
        concept_matches = {kw for kw in target_set if kw in full_text}
        all_matches = direct_matches | concept_matches

        if not all_matches:
            return 0.0

        # Weight by proficiency for direct matches
        weighted = 0.0
        for s in skills:
            sn = _normalize(s["name"])
            if sn in all_matches:
                weight = proficiency_weight.get(s.get("proficiency", "beginner"), 0.25)
                # Also factor in endorsements (capped at 0.2 bonus)
                endorsement_bonus = min(s.get("endorsements", 0) / 100.0, 0.20)
                weighted += weight + endorsement_bonus

        # Normalize: having 2+ matching skills is full score
        return min(weighted / 2.0, 1.0)

    embedding_score = skill_match_score(EMBEDDING_SKILLS)
    vector_db_score = skill_match_score(VECTOR_DB_SKILLS)
    ranking_eval_score = skill_match_score(RANKING_EVAL_SKILLS)
    python_score = skill_match_score(PYTHON_SKILLS)
    nice_to_have_score = skill_match_score(NICE_TO_HAVE_SKILLS)

    # Must-have composite (all 4 are required per JD)
    must_have = (
        embedding_score * 0.30 +
        vector_db_score * 0.25 +
        ranking_eval_score * 0.25 +
        python_score * 0.20
    )

    return {
        "must_have": must_have,
        "nice_to_have": nice_to_have_score,
        "embedding": embedding_score,
        "vector_db": vector_db_score,
        "ranking_eval": ranking_eval_score,
        "python": python_score,
    }


def score_location(candidate: dict[str, Any]) -> float:
    """Score location fit for Pune/Noida-based role."""
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})

    location = _normalize(profile.get("location", ""))
    country = _normalize(profile.get("country", ""))
    willing_to_relocate = signals.get("willing_to_relocate", False)

    # Outside India = low score (no visa sponsorship)
    if country not in ("india", "in", ""):
        if willing_to_relocate:
            return 0.20
        return 0.10

    # In target cities = full score
    if any(city in location for city in TARGET_LOCATIONS):
        return 1.0

    # India but wrong city, willing to relocate = good
    if willing_to_relocate:
        return 0.75

    # India, not in target city, not willing to relocate
    return 0.45


def score_education(candidate: dict[str, Any]) -> float:
    """Score education — small signal, not decisive."""
    education = candidate.get("education", [])
    if not education:
        return 0.30

    tier_scores = {"tier_1": 1.0, "tier_2": 0.80, "tier_3": 0.60, "tier_4": 0.40, "unknown": 0.35}
    cs_ml_fields = {
        "computer science", "cs", "information technology", "it",
        "machine learning", "data science", "artificial intelligence",
        "ai", "ml", "electrical engineering", "electronics",
        "mathematics", "statistics", "engineering",
    }

    best_score = 0.0
    for edu in education:
        tier = edu.get("tier", "unknown")
        field = _normalize(edu.get("field_of_study", ""))
        base = tier_scores.get(tier, 0.35)

        # Bonus for relevant field
        if any(f in field for f in cs_ml_fields):
            base = min(base + 0.10, 1.0)

        best_score = max(best_score, base)

    return best_score


def structured_score(candidate: dict[str, Any]) -> float:
    """
    Combine all structured features into a single 0-1 score.

    Weights (must sum to 1.0):
      career quality     : 0.30
      must-have skills   : 0.30
      experience band    : 0.15
      nice-to-have skills: 0.10
      location           : 0.10
      education          : 0.05
    """
    profile = candidate.get("profile", {})
    yoe = profile.get("years_of_experience", 0)

    exp_score = score_experience_band(yoe)
    career_sc = score_career(candidate)
    skill_scores = score_skills(candidate)
    loc_score = score_location(candidate)
    edu_score = score_education(candidate)

    combined = (
        career_sc * 0.30 +
        skill_scores["must_have"] * 0.30 +
        exp_score * 0.15 +
        skill_scores["nice_to_have"] * 0.10 +
        loc_score * 0.10 +
        edu_score * 0.05
    )
    return combined, skill_scores  # return skill_scores for reasoning


# ---------------------------------------------------------------------------
# Behavioral signal multiplier
# ---------------------------------------------------------------------------

def behavioral_multiplier(signals: dict[str, Any]) -> float:
    """
    Multiplicative modifier based on platform engagement signals.
    Returns a value roughly in [0.02, 1.15].
    A dead/unresponsive profile compounds down to near-zero.
    """
    multiplier = 1.0

    # --- Recency: most important signal --------------------------------------
    try:
        last_active = datetime.strptime(signals["last_active_date"], "%Y-%m-%d").date()
        months_inactive = (REFERENCE_DATE - last_active).days / 30.44
    except (ValueError, KeyError, TypeError):
        months_inactive = 12.0  # assume stale if missing

    if months_inactive > 9:
        multiplier *= 0.15
    elif months_inactive > 6:
        multiplier *= 0.30
    elif months_inactive > 3:
        multiplier *= 0.60
    elif months_inactive > 1:
        multiplier *= 0.85
    # < 1 month = no penalty

    # --- Open to work --------------------------------------------------------
    if not signals.get("open_to_work_flag", False):
        multiplier *= 0.70

    # --- Recruiter response rate (0.4 floor prevents complete zeroing) -------
    rrr = signals.get("recruiter_response_rate", 0.0)
    multiplier *= (0.40 + 0.60 * rrr)

    # --- Interview completion rate -------------------------------------------
    icr = signals.get("interview_completion_rate", 0.5)
    multiplier *= (0.50 + 0.50 * icr)

    # --- Notice period (JD wants sub-30 days, can buy out 30) ----------------
    notice = signals.get("notice_period_days", 60)
    if notice > 90:
        multiplier *= 0.80
    elif notice > 60:
        multiplier *= 0.90
    elif notice <= 30:
        multiplier *= 1.08

    # --- GitHub activity (important for AI engineers) -----------------------
    gh = signals.get("github_activity_score", -1)
    if gh == -1:
        multiplier *= 0.88  # no GitHub linked
    elif gh >= 70:
        multiplier *= 1.12
    elif gh >= 40:
        multiplier *= 1.05
    elif gh < 10:
        multiplier *= 0.92

    # --- Profile completeness -----------------------------------------------
    completeness = signals.get("profile_completeness_score", 50)
    if completeness < 40:
        multiplier *= 0.85
    elif completeness >= 85:
        multiplier *= 1.03

    # --- Verification signals -----------------------------------------------
    verified = sum([
        signals.get("verified_email", False),
        signals.get("verified_phone", False),
        signals.get("linkedin_connected", False),
    ])
    if verified == 0:
        multiplier *= 0.90
    elif verified == 3:
        multiplier *= 1.05

    # --- Offer acceptance rate (track record) --------------------------------
    oar = signals.get("offer_acceptance_rate", -1)
    if oar != -1:
        if oar < 0.3:
            multiplier *= 0.90  # serial offer-ghoster
        elif oar > 0.7:
            multiplier *= 1.03

    # Cap upside, preserve downside
    return min(max(multiplier, 0.01), 1.20)


# ---------------------------------------------------------------------------
# Reasoning generator
# ---------------------------------------------------------------------------

def generate_reasoning(
    candidate: dict[str, Any],
    skill_scores: dict[str, float],
    final_score: float,
    rank: int,
) -> str:
    """
    Generate a 1-2 sentence reasoning string with real profile facts.
    No hallucination — every claim comes from the candidate data.
    """
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])

    title = profile.get("current_title", "Unknown Title")
    company = profile.get("current_company", "Unknown Company")
    yoe = profile.get("years_of_experience", 0)
    location = profile.get("location", "Unknown")

    rrr = signals.get("recruiter_response_rate", 0)
    last_active = signals.get("last_active_date", "unknown")
    notice = signals.get("notice_period_days", "?")
    gh = signals.get("github_activity_score", -1)
    open_to_work = signals.get("open_to_work_flag", False)

    # Identify matched must-have skills for sentence
    skill_names_lower = {s["name"].lower() for s in skills}
    career_text = " ".join(j.get("description", "") for j in career).lower()
    full_text = " ".join(skill_names_lower) + " " + career_text

    matched_must_haves = []
    if skill_scores.get("embedding", 0) > 0.3:
        matched_must_haves.append("embeddings/retrieval")
    if skill_scores.get("vector_db", 0) > 0.3:
        matched_must_haves.append("vector DB")
    if skill_scores.get("ranking_eval", 0) > 0.3:
        matched_must_haves.append("ranking eval")
    if skill_scores.get("python", 0) > 0.3:
        matched_must_haves.append("Python")

    # Build sentence 1 — skills and experience
    if matched_must_haves:
        skills_str = ", ".join(matched_must_haves[:3])
        sentence1 = (
            f"{title} at {company} with {yoe:.1f} yrs experience; "
            f"matched JD requirements: {skills_str}."
        )
    else:
        sentence1 = (
            f"{title} at {company} with {yoe:.1f} yrs experience; "
            f"limited direct match on core JD requirements."
        )

    # Build sentence 2 — behavioral signals + any concerns
    concerns = []
    positives = []

    try:
        last_dt = datetime.strptime(last_active, "%Y-%m-%d").date()
        months_ago = (REFERENCE_DATE - last_dt).days / 30.44
        if months_ago > 6:
            concerns.append(f"inactive {months_ago:.0f} months")
        elif months_ago < 1:
            positives.append("active recently")
    except (ValueError, TypeError):
        pass

    if not open_to_work:
        concerns.append("not marked open-to-work")

    if rrr < 0.3:
        concerns.append(f"low recruiter response rate ({rrr:.0%})")
    elif rrr > 0.6:
        positives.append(f"strong response rate ({rrr:.0%})")

    if isinstance(notice, int) and notice > 90:
        concerns.append(f"long notice period ({notice}d)")
    elif isinstance(notice, int) and notice <= 30:
        positives.append(f"notice ≤30d")

    if gh != -1 and gh >= 60:
        positives.append(f"GitHub score {gh:.0f}")
    elif gh == -1:
        concerns.append("no GitHub linked")

    parts = []
    if positives:
        parts.append("; ".join(positives[:2]))
    if concerns:
        parts.append("concern: " + "; ".join(concerns[:2]))

    sentence2 = (", ".join(parts) + ".").strip() if parts else f"Last active: {last_active}."

    return f"{sentence1} {sentence2}"
