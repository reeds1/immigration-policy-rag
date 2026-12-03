# App image: retrieval (bge-m3 + reranker, on GPU if one is visible) + Streamlit UI.
# The LLM runs in its own container (Ollama), see docker-compose.gpu.yml.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN chmod +x scripts/entrypoint.sh

EXPOSE 8000
# fetch the data snapshot (if data/ is empty) -> load Qdrant (if needed) -> serve
ENTRYPOINT ["scripts/entrypoint.sh"]
