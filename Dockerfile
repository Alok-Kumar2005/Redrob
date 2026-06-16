# Redrob Hackathon — reproduction container.
# Mirrors the Stage-3 constraints: CPU only, no network at ranking time.
#
# Build:
#   docker build -t redrob-ranker .
#
# Run ranking (mount your candidates file in):
#   docker run --rm -v ${PWD}/data:/app/data -v ${PWD}/out:/app/out \
#       redrob-ranker \
#       python rank.py --candidates ./data/candidates.jsonl --out ./out/submission.csv
#
# Run the Streamlit sandbox demo:
#   docker run --rm -p 8501:8501 redrob-ranker streamlit run app.py

FROM python:3.11-slim

WORKDIR /app

# System deps kept minimal; CPU-only wheels for torch/onnxruntime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy code + precomputed artifacts + local model
# (models/ and artifacts/ are committed to the repo so no network is needed)
COPY scorer.py rank.py setup.py precompute.py app.py validate_submission.py ./
COPY models/ ./models/
COPY artifacts/ ./artifacts/

# Streamlit default port
EXPOSE 8501

# Default: launch the demo. Override with `python rank.py ...` for ranking.
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
