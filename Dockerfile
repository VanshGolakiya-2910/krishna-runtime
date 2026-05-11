FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create user early so HOME is set before the model download
RUN useradd -m krishna

# Pre-download models as krishna — cached in /home/krishna/.cache/fastembed
# Only re-runs when requirements.txt changes, not on code-only rebuilds
USER krishna
RUN python -c "\
from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5'); \
from fastembed.rerank.cross_encoder.text_cross_encoder import TextCrossEncoder; TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"
USER root

# Copy source (invalidates on every code change, model layer above stays cached)
COPY . .
RUN chown -R krishna:krishna /app

USER krishna

EXPOSE 11435

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "11435", "--log-level", "info", "--proxy-headers", "--forwarded-allow-ips", "*"]
