# offline_image_rag.py

import cv2
import pytesseract
from pathlib import Path
from ultralytics import YOLO
from ollama import chat, ChatResponse
import chromadb
from chromadb.utils import embedding_functions

# -------------------------------
# 1️⃣ OCR Setup
# -------------------------------
# Make sure Tesseract OCR is installed
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# -------------------------------
# 2️⃣ Object Detection Setup
# -------------------------------
model = YOLO("yolov8n.pt")  # offline YOLOv8 small model

# -------------------------------
# 3️⃣ Setup Chroma vector store
# -------------------------------
chroma_client = chromadb.Client()
embedding_fn = embedding_functions.DefaultEmbeddingFunction()

collection_name = "image_rag"
if collection_name in [c.name for c in chroma_client.list_collections()]:
    collection = chroma_client.get_collection(name=collection_name)
else:
    collection = chroma_client.create_collection(
        name=collection_name,
        embedding_function=embedding_fn
    )

# -------------------------------
# 4️⃣ Process Image
# -------------------------------
def process_image(image_path: str) -> str:
    img = cv2.imread(image_path)
    if img is None:
        return "Image not found!"

    # OCR
    text = pytesseract.image_to_string(img)
    ocr_text = text.strip() if text.strip() else "No text detected."

    # Object detection
    results = model(img)
    detected_objects = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]
            detected_objects.append(f"{label} ({conf:.2f})")

    objects_desc = ", ".join(detected_objects) if detected_objects else "No objects detected."

    # Combine OCR + Objects
    context = f"OCR Text: {ocr_text}\nDetected Objects: {objects_desc}"
    return context

# -------------------------------
# 5️⃣ Ingest Images into Chroma
# -------------------------------
def ingest_image(image_path: str):
    context = process_image(image_path)
    # Store in vector DB
    collection.add(
        ids=[Path(image_path).stem],
        documents=[context]
    )
    print(f"Ingested image {image_path} into vector store.")

# -------------------------------
# 6️⃣ Query / Chatbot
# -------------------------------
def query_image_bot(user_query: str, n_results: int = 3):
    results = collection.query(
        query_texts=[user_query],
        n_results=n_results
    )
    retrieved_contexts = results['documents'][0]
    context = "\n".join(retrieved_contexts)

    prompt = f"Context from images:\n{context}\n\nQuestion: {user_query}\nAnswer:"
    response: ChatResponse = chat(
        model='gemma3:1b',
        messages=[{"role": "user", "content": prompt}]
    )

    print("\n--- Chatbot Answer ---")
    print(response.message.content)

# -------------------------------
# 7️⃣ CLI Usage
# -------------------------------
if __name__ == "__main__":
    image_paths = input("Enter image paths separated by commas: ").split(",")
    image_paths = [p.strip() for p in image_paths]

    for image_path in image_paths:
        if Path(image_path).exists():
            ingest_image(image_path)
        else:
            print(f"File not found: {image_path}")

    while True:
        user_input = input("\nEnter your question (or 'exit' to quit): ")
        if user_input.lower() == "exit":
            break
        query_image_bot(user_input)
