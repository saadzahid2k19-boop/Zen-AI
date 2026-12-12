# Zen AI in one container: the FastAPI backend (port 8000, inside only) and the Streamlit app (port 7860).
# Build:  docker build -t zen-ai .      Run:  docker run -p 7860:7860 -e GEMINI_API_KEY=... zen-ai
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    ZEN_LOG_DIR=/tmp/zen-logs

WORKDIR /app

# The CPU-only version of PyTorch (the search models are small; a GPU build would be 2+ GB bigger)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu  # also listed in requirements.txt
COPY requirements.txt .
RUN pip install -r requirements.txt

# Download the two search models into the image, so the app starts fast and never needs Hugging Face at run time
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY . .

# Run as an ordinary user, not root (many hosts, e.g. Hugging Face Spaces, require user 1000)
RUN useradd -m -u 1000 user && chown -R user /app
USER user

EXPOSE 7860
CMD ["sh", "start.sh"]
