# offline_rag_chatbot.py

import os
from typing import List
from ollama import chat, ChatResponse
import chromadb
from chromadb.utils import embedding_functions
import PyPDF2
import docx
from langchain.text_splitter import RecursiveCharacterTextSplitter

# -------------------------------
# 1️⃣ Helper functions
# -------------------------------

def extract_text_from_pdf(pdf_path: str) -> str:
    text = ""
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(docx_path: str) -> str:
    doc = docx.Document(docx_path)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text

def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_text(text)

# -------------------------------
# 2️⃣ Setup Chroma vector store
# -------------------------------

chroma_client = chromadb.Client()
embedding_fn = embedding_functions.DefaultEmbeddingFunction()

collection_name = "offlinerag"
if collection_name in [c.name for c in chroma_client.list_collections()]:
    collection = chroma_client.get_collection(name=collection_name)
else:
    collection = chroma_client.create_collection(
        name=collection_name,
        embedding_function=embedding_fn
    )

# -------------------------------
# 3️⃣ Ingest PDF/DOCX
# -------------------------------

def ingest_file(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        text = extract_text_from_pdf(file_path)
    elif ext == ".docx":
        text = extract_text_from_docx(file_path)
    else:
        print("Unsupported file type!")
        return

    chunks = chunk_text(text)
    ids = [f"{os.path.basename(file_path)}_{i}" for i in range(len(chunks))]

    collection.add(
        ids=ids,
        documents=chunks
    )
    print(f"Ingested {len(chunks)} chunks from {file_path} into vector store.")

# -------------------------------
# 4️⃣ Querying / Chatbot
# -------------------------------

def query_bot(user_query: str, n_results: int = 3):
    results = collection.query(
        query_texts=[user_query],
        n_results=n_results
    )

    retrieved_docs = results['documents'][0]
    context = "\n".join(retrieved_docs)

    prompt = f"Context: {context}\n\nQuestion: {user_query}\nAnswer:"
    response: ChatResponse = chat(
        model='gemma3:1b',
        messages=[{"role": "user", "content": prompt}]
    )

    print("\n--- Chatbot Answer ---")
    print(response.message.content)

# -------------------------------
# 5️⃣ Example Usage (with CLI input)
# -------------------------------

if __name__ == "__main__":
    print("=== Offline RAG Chatbot ===")
    file_paths = input("Enter PDF/DOCX file paths (comma separated): ").strip().split(",")

    for file_path in file_paths:
        file_path = file_path.strip().strip('"').strip("'")
        if os.path.exists(file_path):
            ingest_file(file_path)
        else:
            print(f"⚠️ File not found: {file_path}")

    print("\nFiles ingested successfully! You can now ask questions.")
    while True:
        user_input = input("\nEnter your question (or 'exit' to quit): ")
        if user_input.lower() == "exit":
            break
        query_bot(user_input)
