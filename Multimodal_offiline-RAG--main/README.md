# Multimodal RAG Chatbot Setup and Usage Guide

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Install Ollama (if not already installed)
- Download from: https://ollama.ai/
- Pull the required model: `ollama pull gemma3:1b`

### 3. Install Tesseract OCR (for image text extraction)
- Download from: https://github.com/tesseract-ocr/tesseract
- Make sure it's installed at: `C:\Program Files\Tesseract-OCR\tesseract.exe`

### 4. Run the Application
```bash
streamlit run multimodal_chatbot.py
```
Or double-click `run_chatbot.bat` on Windows.

## 📋 Features

### Supported File Types
- **Documents**: PDF, DOCX, DOC
- **Images**: JPG, JPEG, PNG, BMP, TIFF, WEBP
- **Audio**: WAV, MP3, M4A, MP4, FLAC, OGG

### Key Capabilities
1. **Automatic File Type Detection**: Upload any supported file and the system automatically processes it
2. **Multimodal Processing**:
   - PDFs/DOCX: Text extraction and chunking
   - Images: OCR text extraction + YOLO object detection
   - Audio: Speech-to-text transcription using Whisper
3. **Unified Search**: Ask questions across all uploaded content types
4. **Citation Transparency**: Every answer includes source citations
5. **Cross-Modal Understanding**: Find connections between text, images, and audio

## 🎯 Usage Examples

### Upload Files
1. Use the sidebar to upload multiple files of different types
2. Watch as each file is automatically processed based on its type
3. See confirmation when files are successfully ingested

### Ask Questions
- "What are the main topics discussed in the uploaded documents?"
- "Show me information about the image that contains a person"
- "What was mentioned in the audio about project timelines?"
- "Find any content related to international development"

### View Citations
- Each answer includes numbered citations [1], [2], etc.
- Expand the "View Citations" section to see source files
- Citations show file name and content type (document/image/audio)

## 🔧 Configuration

### Model Settings (in multimodal_chatbot.py)
```python
LLM_MODEL = "gemma3:1b"  # Ollama model for responses
CHUNK_SIZE = 500         # Text chunk size for processing
CHUNK_OVERLAP = 50       # Overlap between text chunks
```

### Whisper Settings (for audio)
- Model: "small" (balance of speed and accuracy)
- Device: "cpu" (change to "cuda" if you have GPU)
- Compute: "int8" (for CPU efficiency)

## 🏗️ Architecture

### Vector Storage
- Uses ChromaDB for vector embeddings
- Separate collections for documents, images, and audio
- Automatic embedding generation for semantic search

### Processing Pipeline
1. **File Upload** → **Type Detection** → **Content Extraction**
2. **Text Chunking** → **Vector Embedding** → **Storage in ChromaDB**
3. **Query Processing** → **Multi-modal Retrieval** → **LLM Response Generation**

### Cross-Modal Connections
- Semantic search across all modalities
- Unified vector space for finding related content
- Context-aware answer generation with proper citations

## 🛠️ Troubleshooting

### Common Issues
1. **Tesseract not found**: Make sure OCR is properly installed
2. **Ollama connection**: Ensure Ollama service is running
3. **YOLO model**: The `yolov8n.pt` file should be in the same directory
4. **Memory issues**: Reduce CHUNK_SIZE if processing large files

### Dependencies
All major dependencies are in `requirements.txt`. Additional system dependencies:
- Tesseract OCR (for image text extraction)
- Ollama (for LLM responses)
- FFmpeg (may be needed for some audio formats)

## 📊 Performance Notes

- **Processing Speed**: Documents are fastest, audio takes longest (due to transcription)
- **Memory Usage**: Adjust chunk sizes based on available RAM
- **Accuracy**: Larger Whisper models give better audio transcription but are slower
-- **Search Quality**: More diverse content types improve cross-modal search results

## ☁️ AWS EC2 Deployment

### Recommended Instance Types
- CPU-only (default): t3.large / t3.xlarge
- Optional GPU (faster Whisper/YOLO): g4dn.xlarge (set WHISPER_DEVICE=cuda)

### Security Group
- Inbound: 22 (SSH), 8501 (Streamlit), 11434 (Ollama API, optional)
- Restrict to your IP for admin access where possible.

### Manual Install (Ubuntu 22.04)
```bash
sudo apt update
sudo apt install -y python3-pip python3-venv tesseract-ocr ffmpeg libgl1 libglib2.0-0 curl git
curl -fsSL https://ollama.com/install.sh | sh
ollama pull gemma3:1b
git clone <repo-url> multimodal-rag
cd multimodal-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir chroma_store
export CHROMA_PERSIST_DIR=$(pwd)/chroma_store
streamlit run multimodal_chatbot.py --server.address 0.0.0.0 --server.port 8501
```

### Docker / Compose
```bash
cp .env.example .env
docker compose up -d --build
curl http://<EC2_PUBLIC_IP>:8501
```

### Key Environment Variables
| Var | Description | Default |
|-----|-------------|---------|
| WHISPER_DEVICE | cpu or cuda | cpu |
| WHISPER_MODEL_SIZE | tiny|base|small|medium|large-v3 | small |
| WHISPER_COMPUTE_TYPE | int8 (cpu) / float16 (gpu) | int8 |
| YOLO_MODEL_PATH | YOLO weights path | /app/yolov8n.pt |
| CHROMA_PERSIST_DIR | Chroma storage path | /app/chroma_store |
| OLLAMA_HOST | Ollama endpoint | http://ollama:11434 |

### Persistence
- Vector DB: mounted `chroma_data` volume (docker) or `chroma_store` dir (manual)
- Ollama models: `ollama_data` volume (compose)

### Maintenance
```bash
docker compose logs -f app
docker compose logs -f ollama
docker compose pull && docker compose up -d --build
```

### GPU Enablement
Install NVIDIA drivers & container runtime, then set:
```bash
export WHISPER_DEVICE=cuda
export WHISPER_COMPUTE_TYPE=float16
```

### Systemd Alternative
Create `/etc/systemd/system/multimodal-rag.service` and enable for non-container deployments.

### Troubleshooting
| Issue | Fix |
|-------|-----|
| Ollama not reachable | Check port 11434, container health, OLLAMA_HOST env |
| OCR fails | Ensure `tesseract-ocr` installed |
| Slow transcription | Use smaller Whisper model or GPU |
| Lost vectors after restart | Set and persist CHROMA_PERSIST_DIR |