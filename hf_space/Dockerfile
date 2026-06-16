# HuggingFace Docker Space — Redrob Candidate Ranker demo.
# HF runs containers as a non-root user (uid 1000) and routes traffic to app_port (8501).

FROM python:3.11-slim

# System build deps for the ML wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Non-root user required by HF Spaces
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Install dependencies first (layer caching)
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code. The JD embedding is recomputed at startup (sub-second), so no
# data files are needed in the build context.
COPY --chown=user app.py scorer.py setup.py ./

USER user

EXPOSE 8501

CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.enableCORS=false", \
     "--server.enableXsrfProtection=false"]
