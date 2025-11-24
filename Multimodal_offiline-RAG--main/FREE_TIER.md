# Free Tier Optimization Guide

This project is heavy for a micro instance (1 GiB RAM). These adjustments aim to keep it minimally functional on a free-tier EC2 (t3.micro or t2.micro).

## Strategy Overview
1. Disable high-memory modalities (images OCR/object detection, audio transcription) by default.
2. Use smallest Whisper model (`tiny`) only when enabling audio.
3. Lazy-load YOLO and Whisper so they do not allocate memory until needed.
4. Reduce text chunk sizes to lower embedding memory footprint.
5. Keep only document ingestion active for stable baseline.
6. Consider swapping to an even smaller LLM model; local LLMs are memory-intensive and may still struggle.

## Environment Variables (see `.env.example`)
```
ENABLE_DOCS=1
ENABLE_IMAGES=0
ENABLE_AUDIO=0
WHISPER_MODEL_SIZE=tiny
LLM_MODEL=gemma3:1b
CHUNK_SIZE=400
CHUNK_OVERLAP=40
```

## Practical Expectations
- Local LLM may be slow or may OOM; if this happens, switch to a hosted API (not free-tier purely) or upgrade instance.
- Document ingestion should work; avoid uploading many large PDFs at once.
- If you need images/audio temporarily: set `ENABLE_IMAGES=1` or `ENABLE_AUDIO=1`, restart app, process, then revert.

## Memory Tips
- Keep number of concurrent users to 1.
- Remove unused collections (delete Chroma data if large).
- Avoid running Docker + large containers; consider a direct `venv` install for micro.

## Swap File (Optional)
Adding a small swap can prevent immediate crashes (may incur IO & slower performance):
```bash
sudo fallocate -l 1G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

## When to Upgrade
- Repeated OOM errors in logs.
- Need audio or image processing regularly.
- Need faster response times.
Upgrade to `t3.large` (8 GiB) for balanced performance.

## Minimal Run (No Docker)
```bash
sudo apt update
sudo apt install -y python3-pip python3-venv tesseract-ocr ffmpeg libgl1 libglib2.0-0 git curl
curl -fsSL https://ollama.com/install.sh | sh
ollama pull gemma3:1b
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ENABLE_DOCS=1 ENABLE_IMAGES=0 ENABLE_AUDIO=0 WHISPER_MODEL_SIZE=tiny CHUNK_SIZE=400 CHUNK_OVERLAP=40
streamlit run multimodal_chatbot.py --server.address 0.0.0.0 --server.port 8501
```

## Troubleshooting
| Symptom | Action |
|---------|--------|
| OOM / Killed | Disable modalities, reduce CHUNK_SIZE further (300), enable swap, upgrade instance |
| Slow LLM | Choose smaller model or remote API |
| High CPU | Limit number/size of documents ingested |

