FROM python:3.11-slim

# System deps: tesseract, ffmpeg, libs for opencv & whisper
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model weights
COPY . /app

# Expose Streamlit port
EXPOSE 8501

# Default env values (override via docker-compose or .env)
ENV WHISPER_DEVICE=cpu \
    WHISPER_MODEL_SIZE=small \
    WHISPER_COMPUTE_TYPE=int8 \
    YOLO_MODEL_PATH=/app/yolov8n.pt \
    CHROMA_PERSIST_DIR=/app/chroma_store

# Create persistence directory
RUN mkdir -p /app/chroma_store

# Healthcheck: ensure app responds on port
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["bash", "entrypoint.sh"]
