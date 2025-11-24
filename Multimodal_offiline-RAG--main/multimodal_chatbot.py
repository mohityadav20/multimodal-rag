import streamlit as st
import os
import tempfile
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
import mimetypes

# Import core dependencies
try:
    import chromadb
    from chromadb.utils import embedding_functions
    from ollama import chat, ChatResponse
    import PyPDF2
    import docx
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    DEPENDENCIES_AVAILABLE = True
except ImportError as e:
    st.error(f"Missing dependency: {e}")
    st.error("Please install required packages: pip install -r requirements.txt")
    DEPENDENCIES_AVAILABLE = False

# Import optional dependencies based on enabled features
ENABLE_IMAGES = os.getenv("ENABLE_IMAGES", "0") == "1"
ENABLE_AUDIO = os.getenv("ENABLE_AUDIO", "0") == "1"

if ENABLE_IMAGES:
    try:
        import cv2
        import pytesseract
        from ultralytics import YOLO
    except ImportError:
        ENABLE_IMAGES = False
        st.warning("Image processing disabled: missing cv2, pytesseract, or ultralytics")

if ENABLE_AUDIO:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        ENABLE_AUDIO = False
        st.warning("Audio processing disabled: missing faster-whisper")

# Configure Streamlit page
st.set_page_config(
    page_title="Multimodal RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Check if dependencies are available
if not DEPENDENCIES_AVAILABLE:
    st.stop()

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []
if "chroma_collections" not in st.session_state:
    st.session_state.chroma_collections = {}

# Configuration
SUPPORTED_FORMATS = {
    'documents': ['.pdf', '.docx', '.doc'],
    'images': ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'],
    'audio': ['.wav', '.mp3', '.m4a', '.mp4', '.flac', '.ogg']
}

LLM_MODEL = os.getenv("LLM_MODEL", "gemma3:1b")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 400))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 40))

# Configure Tesseract path for Windows (only if image processing enabled)
if ENABLE_IMAGES and os.name == 'nt':  # Windows
    tesseract_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Users\AppData\Local\Tesseract-OCR\tesseract.exe",
        "tesseract"  # If in PATH
    ]
    for path in tesseract_paths:
        if os.path.exists(path) or path == "tesseract":
            try:
                import pytesseract
                pytesseract.pytesseract.tesseract_cmd = path
            except:
                pass
            break

# Helper functions for processing different file types
def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from PDF file"""
    text = ""
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(docx_path: str) -> str:
    """Extract text from DOCX file"""
    doc = docx.Document(docx_path)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text

def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    """Split text into chunks using LangChain splitter"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_text(text)

def chunk_text_simple(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """Simple text chunking for audio transcripts"""
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]

ENABLE_DOCS = os.getenv("ENABLE_DOCS", "1") == "1"

class MultimodalRAG:
    def __init__(self):
        chroma_path = os.getenv("CHROMA_PERSIST_DIR")
        if chroma_path:
            try:
                self.chroma_client = chromadb.PersistentClient(path=chroma_path)
            except Exception:
                self.chroma_client = chromadb.Client()
        else:
            self.chroma_client = chromadb.Client()
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        self.collections = {}
        self.setup_collections()
        
    def setup_collections(self):
        """Initialize or get existing collections for each modality"""
        collection_names = []
        if ENABLE_DOCS:
            collection_names.append('documents')
        if ENABLE_IMAGES:
            collection_names.append('images')
        if ENABLE_AUDIO:
            collection_names.append('audio')
        
        for name in collection_names:
            if name in [c.name for c in self.chroma_client.list_collections()]:
                self.collections[name] = self.chroma_client.get_collection(name=name)
            else:
                self.collections[name] = self.chroma_client.create_collection(
                    name=name,
                    embedding_function=self.embedding_fn
                )
    
    def detect_file_type(self, filename: str) -> Optional[str]:
        """Detect file type based on extension"""
        ext = Path(filename).suffix.lower()
        
        for category, extensions in SUPPORTED_FORMATS.items():
            if ext in extensions:
                return category
        return None
    
    def process_document(self, file_path: str, filename: str) -> Dict[str, Any]:
        """Process PDF or DOCX files"""
        try:
            ext = Path(filename).suffix.lower()
            
            if ext == '.pdf':
                text = extract_text_from_pdf(file_path)
            elif ext in ['.docx', '.doc']:
                text = extract_text_from_docx(file_path)
            else:
                return {"success": False, "error": "Unsupported document format"}
            
            if not text.strip():
                return {"success": False, "error": "No text extracted from document"}
            
            chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
            timestamp = int(time.time())
            ids = [f"{Path(filename).stem}_{timestamp}_{i}" for i in range(len(chunks))]
            
            self.collections['documents'].add(
                ids=ids,
                documents=chunks,
                metadatas=[{"source": filename, "type": "document"}] * len(chunks)
            )
            
            return {
                "success": True,
                "chunks_count": len(chunks),
                "text_preview": text[:200] + "..." if len(text) > 200 else text
            }
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    _yolo_model = None
    def _get_yolo(self):
        if not ENABLE_IMAGES:
            return None
        if self._yolo_model is None:
            yolo_model_path = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt")
            try:
                self._yolo_model = YOLO(yolo_model_path)
            except Exception:
                self._yolo_model = None
        return self._yolo_model

    def process_image(self, file_path: str, filename: str) -> Dict[str, Any]:
        """Process image files with OCR and object detection"""
        try:
            # Load YOLO model
            model = self._get_yolo()
            if model is None:
                return {"success": False, "error": "Image processing disabled or YOLO load failed."}
            
            img = cv2.imread(file_path)
            if img is None:
                return {"success": False, "error": "Could not load image"}
            
            # OCR
            try:
                text = pytesseract.image_to_string(img)
                ocr_text = text.strip() if text.strip() else "No text detected."
            except:
                ocr_text = "OCR processing failed."
            
            # Object detection
            try:
                results = model(img)
                detected_objects = []
                for r in results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        label = model.names[cls_id]
                        detected_objects.append(f"{label} ({conf:.2f})")
                
                objects_desc = ", ".join(detected_objects) if detected_objects else "No objects detected."
            except:
                objects_desc = "Object detection failed."
            
            # Combine context
            context = f"OCR Text: {ocr_text}\nDetected Objects: {objects_desc}"
            timestamp = int(time.time())
            doc_id = f"{Path(filename).stem}_{timestamp}"
            
            self.collections['images'].add(
                ids=[doc_id],
                documents=[context],
                metadatas=[{"source": filename, "type": "image", "ocr_text": ocr_text, "objects": objects_desc}]
            )
            
            return {
                "success": True,
                "ocr_text": ocr_text,
                "detected_objects": objects_desc
            }
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    _whisper_model = None
    def _get_whisper(self):
        if not ENABLE_AUDIO:
            return None
        if self._whisper_model is None:
            whisper_device = os.getenv("WHISPER_DEVICE", "cpu")
            compute_type = "int8" if whisper_device == "cpu" else os.getenv("WHISPER_COMPUTE_TYPE", "float16")
            whisper_model_size = os.getenv("WHISPER_MODEL_SIZE", "tiny")  # tiny for free-tier
            try:
                self._whisper_model = WhisperModel(whisper_model_size, device=whisper_device, compute_type=compute_type)
            except Exception:
                self._whisper_model = None
        return self._whisper_model

    def process_audio(self, file_path: str, filename: str) -> Dict[str, Any]:
        """Process audio files with speech-to-text"""
        try:
            # Transcribe audio
            model = self._get_whisper()
            if model is None:
                return {"success": False, "error": "Audio processing disabled or Whisper load failed."}
            segments, info = model.transcribe(file_path, language=None, beam_size=5, vad_filter=True)
            
            parts = []
            for seg in segments:
                if seg.text:
                    parts.append(seg.text.strip())
            
            transcript = " ".join(parts).strip()
            
            if not transcript:
                return {"success": False, "error": "No speech detected in audio"}
            
            chunks = chunk_text_simple(transcript, CHUNK_SIZE, CHUNK_OVERLAP)
            timestamp = int(time.time())
            ids = [f"{Path(filename).stem}_{timestamp}_{i}" for i in range(len(chunks))]
            
            self.collections['audio'].add(
                ids=ids,
                documents=chunks,
                metadatas=[{"source": filename, "type": "audio", "language": info.language}] * len(chunks)
            )
            
            return {
                "success": True,
                "transcript_preview": transcript[:200] + "..." if len(transcript) > 200 else transcript,
                "chunks_count": len(chunks),
                "language": info.language
            }
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def query_multimodal(self, query: str, n_results: int = 3) -> Dict[str, Any]:
        """Query across all modalities and return unified results"""
        all_results = []
        
        # Query each collection
        for modality, collection in self.collections.items():
            try:
                results = collection.query(
                    query_texts=[query],
                    n_results=n_results
                )
                
                if results['documents'][0]:  # If there are results
                    for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
                        all_results.append({
                            'content': doc,
                            'source': metadata.get('source', 'Unknown'),
                            'type': metadata.get('type', modality),
                            'modality': modality,
                            'distance': results.get('distances', [[]])[0][i] if results.get('distances') else 0
                        })
            except Exception as e:
                st.error(f"Error querying {modality}: {e}")
        
        # Sort by relevance (distance) and limit results
        all_results.sort(key=lambda x: x['distance'])
        top_results = all_results[:n_results * 2]  # Get more diverse results
        
        if not top_results:
            return {"success": False, "error": "No relevant content found"}
        
        # Generate response
        context_parts = []
        citations = []
        
        for i, result in enumerate(top_results, 1):
            context_parts.append(f"[{i}] {result['content']}")
            citations.append({
                'number': i,
                'source': result['source'],
                'type': result['type'],
                'modality': result['modality']
            })
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""Based on the following multimodal context, answer the user's question. 
        Include citation numbers [1], [2], etc. when referencing specific information.

Context:
{context}

Question: {query}

Answer:"""
        
        try:
            response: ChatResponse = chat(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}]
            )
            
            return {
                "success": True,
                "answer": response.message.content,
                "citations": citations,
                "context_used": len(top_results)
            }
        except Exception as e:
            return {"success": False, "error": f"LLM generation failed: {e}"}

# Initialize RAG system
@st.cache_resource
def get_rag_system():
    return MultimodalRAG()

rag_system = get_rag_system()

# Streamlit UI
st.title("🤖 Multimodal RAG Chatbot")
st.markdown("**Upload documents, images, or audio files and ask questions across all your content!**")

# Sidebar for file upload
with st.sidebar:
    st.header("📁 Upload Files")
    
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=['pdf', 'docx', 'doc', 'jpg', 'jpeg', 'png', 'bmp', 'tiff', 'webp', 'wav', 'mp3', 'm4a', 'mp4', 'flac', 'ogg'],
        accept_multiple_files=True,
        help="Supported: PDF, DOCX, Images (JPG, PNG, etc.), Audio (WAV, MP3, etc.)"
    )
    
    if uploaded_files:
        st.subheader("Processing Files...")
        
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in [f['name'] for f in st.session_state.uploaded_files]:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                
                # Detect file type and process
                file_type = rag_system.detect_file_type(uploaded_file.name)
                
                if file_type is None:
                    st.error(f"❌ Unsupported file type: {uploaded_file.name}")
                    continue
                
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    if file_type == 'documents':
                        result = rag_system.process_document(tmp_path, uploaded_file.name)
                    elif file_type == 'images':
                        result = rag_system.process_image(tmp_path, uploaded_file.name)
                    elif file_type == 'audio':
                        result = rag_system.process_audio(tmp_path, uploaded_file.name)
                
                # Clean up temp file
                os.unlink(tmp_path)
                
                if result['success']:
                    st.success(f"✅ {uploaded_file.name}")
                    st.session_state.uploaded_files.append({
                        'name': uploaded_file.name,
                        'type': file_type,
                        'result': result
                    })
                else:
                    st.error(f"❌ {uploaded_file.name}: {result['error']}")
    
    # Display uploaded files with remove option
    if st.session_state.uploaded_files:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.subheader("📋 Processed Files")
        with col2:
            if st.button("🗑️ Clear All", help="Remove all files and clear vector databases"):
                try:
                    # Clear all vector databases
                    for collection_name, collection in rag_system.collections.items():
                        all_ids = collection.get()['ids']
                        if all_ids:
                            collection.delete(ids=all_ids)
                    
                    # Clear session state
                    st.session_state.uploaded_files = []
                    st.success("✅ All files and vector data cleared!")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error clearing data: {e}")
        files_to_remove = []
        
        for i, file_info in enumerate(st.session_state.uploaded_files):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"**{file_info['name']}** ({file_info['type']})")
            with col2:
                if st.button("🗑️", key=f"remove_{i}", help=f"Remove {file_info['name']}"):
                    files_to_remove.append(i)
        
        # Remove files if any were marked for removal
        if files_to_remove:
            for index in sorted(files_to_remove, reverse=True):
                removed_file = st.session_state.uploaded_files.pop(index)
                
                # Remove from vector database as well
                try:
                    filename_stem = Path(removed_file['name']).stem
                    file_type = removed_file['type']
                    
                    # Get all document IDs that match this file
                    collection = rag_system.collections[file_type]
                    all_ids = collection.get()['ids']
                    
                    # Find IDs that belong to this file (they contain the filename)
                    ids_to_delete = [id for id in all_ids if filename_stem in id]
                    
                    if ids_to_delete:
                        collection.delete(ids=ids_to_delete)
                        st.success(f"✅ Removed: {removed_file['name']} (and {len(ids_to_delete)} chunks from vector DB)")
                    else:
                        st.success(f"✅ Removed: {removed_file['name']}")
                        
                except Exception as e:
                    st.warning(f"⚠️ Removed from UI but couldn't clean vector DB: {e}")
                    
            st.rerun()

# Main chat interface
col1, col2 = st.columns([3, 1])
with col1:
    st.subheader("💬 Chat Interface")
with col2:
    if st.button("🆕 New Chat", help="Start a fresh conversation"):
        st.session_state.messages = []
        st.success("✅ Chat cleared! Starting fresh conversation.")
        st.rerun()

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "citations" in message:
            with st.expander("📚 View Citations"):
                for citation in message["citations"]:
                    st.write(f"**[{citation['number']}]** {citation['source']} ({citation['type']})")

# Chat input
if prompt := st.chat_input("Ask anything about your uploaded files..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        if not st.session_state.uploaded_files:
            st.markdown("⚠️ Please upload some files first to start asking questions!")
        else:
            with st.spinner("Searching through your files..."):
                result = rag_system.query_multimodal(prompt)
            
            if result['success']:
                st.markdown(result['answer'])
                
                # Add assistant message with citations
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": result['answer'],
                    "citations": result['citations']
                })
                
                # Display citations
                with st.expander("📚 View Citations"):
                    for citation in result['citations']:
                        st.write(f"**[{citation['number']}]** {citation['source']} ({citation['type']})")
                
                st.info(f"Used {result['context_used']} relevant pieces of content")
            else:
                error_msg = f"❌ {result['error']}"
                st.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Footer
st.markdown("---")
st.markdown("**Features:** 📄 PDF/DOCX Processing | 🖼️ Image OCR & Object Detection | 🎵 Audio Transcription | 🔍 Cross-Modal Search")