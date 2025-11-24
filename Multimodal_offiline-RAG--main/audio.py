# offline_audio_rag_chatbot.py
# Usage:
#  python offline_audio_rag_chatbot.py
# then input audio paths (comma separated) when prompted

import os
import sys
import time
from pathlib import Path
from typing import List

from faster_whisper import WhisperModel
import chromadb
from chromadb.utils import embedding_functions
from ollama import chat, ChatResponse

# -----------------------
# Config
# -----------------------
DEFAULT_WHISPER_MODEL = "small"   # tiny|base|small|medium|large-v3
WHISPER_DEVICE = "cpu"            # "cpu" or "cuda"
WHISPER_COMPUTE = "int8"          # "int8" for CPU, "float16" for GPU usually
CHROMA_COLLECTION = "audio_rag"
CHUNK_SIZE = 800                  # characters per chunk (tune as needed)
CHUNK_OVERLAP = 100               # overlap between chunks
N_RESULTS = 3                     # how many relevant chunks to retrieve per query
LLM_MODEL = "gemma3:1b"           # ollama model

# -----------------------
# Helpers
# -----------------------
def chunk_text_simple(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]

# -----------------------
# Transcription
# -----------------------
def transcribe_audio_file(audio_path: str,
                          model_size: str = DEFAULT_WHISPER_MODEL,
                          device: str = WHISPER_DEVICE,
                          compute_type: str = WHISPER_COMPUTE,
                          language: str | None = None) -> str:
    if not Path(audio_path).exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(audio_path, language=language, beam_size=5, vad_filter=True)

    parts = []
    for seg in segments:
        if seg.text:
            parts.append(seg.text.strip())
    transcript = " ".join(parts).strip()
    return transcript

# -----------------------
# Chroma setup
# -----------------------
chroma_client = chromadb.Client()
embedding_fn = embedding_functions.DefaultEmbeddingFunction()

if CHROMA_COLLECTION in [c.name for c in chroma_client.list_collections()]:
    collection = chroma_client.get_collection(name=CHROMA_COLLECTION)
else:
    collection = chroma_client.create_collection(
        name=CHROMA_COLLECTION,
        embedding_function=embedding_fn
    )

# -----------------------
# Ingest audio -> transcribe -> chunk -> store
# -----------------------
def ingest_audio(audio_path: str):
    print(f"[+] Transcribing: {audio_path} ...")
    transcript = transcribe_audio_file(audio_path)
    if not transcript:
        print(f"[!] No speech/text found in: {audio_path}")
        return

    chunks = chunk_text_simple(transcript)
    base = Path(audio_path).stem
    timestamp = int(time.time())
    ids = [f"{base}_{timestamp}_{i}" for i in range(len(chunks))]

    # store text chunks in Chroma
    collection.add(ids=ids, documents=chunks, metadatas=[{"source": audio_path}]*len(chunks))
    print(f"[+] Ingested {len(chunks)} chunks from {audio_path} into collection '{CHROMA_COLLECTION}'.")

# -----------------------
# Query + LLM
# -----------------------
def query_chatbot(user_query: str, n_results: int = N_RESULTS):
    # retrieve
    results = collection.query(query_texts=[user_query], n_results=n_results)
    retrieved_docs = results.get("documents", [[]])[0]
    if not retrieved_docs:
        print("[!] No relevant audio chunks found.")
        return

    context = "\n\n".join(retrieved_docs)
    prompt = f"Context (from audio transcripts):\n{context}\n\nQuestion: {user_query}\nAnswer succinctly:"

    response: ChatResponse = chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}])
    # print the model's reply
    try:
        print("\n--- Answer ---")
        print(response.message.content)
    except Exception:
        # fallback - print whole response object
        print(response)

# -----------------------
# CLI flow
# -----------------------
def main():
    print("=== Offline Audio RAG Chatbot ===")
    audio_input = input("Enter audio file paths (comma separated), or a directory: ").strip()
    if not audio_input:
        print("No input provided. Exiting.")
        sys.exit(0)

    # if a single directory provided, ingest all audio files inside
    if os.path.isdir(audio_input):
        audio_files = [str(p) for p in Path(audio_input).glob("*") if p.suffix.lower() in {".wav", ".mp3", ".m4a", ".mp4", ".flac"}]
    else:
        # comma separated list
        items = [x.strip() for x in audio_input.split(",")]
        audio_files = []
        for it in items:
            if os.path.isdir(it):
                audio_files += [str(p) for p in Path(it).glob("*") if p.suffix.lower() in {".wav", ".mp3", ".m4a", ".mp4", ".flac"}]
            else:
                audio_files.append(it)

    # ingest each file
    for af in audio_files:
        if Path(af).exists():
            ingest_audio(af)
        else:
            print(f"[!] File not found: {af}")

    # chat loop
    print("\nIngestion complete. Enter questions (type 'exit' to quit).")
    while True:
        q = input("\nYour question: ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break
        query_chatbot(q)

if __name__ == "__main__":
    main()
