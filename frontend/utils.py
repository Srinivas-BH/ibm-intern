import io
import os
from pypdf import PdfReader
from pdf2image import convert_from_bytes
import pytesseract
import numpy as np
import faiss

# Point to bundled Poppler binaries inside project
BUNDLED_POPPLER_PATH = os.path.join(os.path.dirname(__file__), "poppler", "bin")

def extract_text_from_pdf(uploaded_file):
    """Extract text from PDF, with OCR fallback if no text is found."""
    file_bytes = uploaded_file.read()
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text

    if not text.strip():  # OCR fallback
        # Convert PDF pages to images using bundled Poppler
        images = convert_from_bytes(file_bytes, poppler_path=BUNDLED_POPPLER_PATH)
        for img in images:
            text += pytesseract.image_to_string(img)
    return text.strip()

def chunk_text(text, chunk_size=500, overlap=50):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def embed_chunks(chunks, embedder):
    if not chunks:
        return np.array([])
    return np.array(embedder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True))

def build_faiss_index_from_embeddings(embeddings):
    if embeddings.size == 0:
        raise ValueError("No embeddings to index. Check if your PDF has text.")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index
