import os
import io
import streamlit as st
from pathlib import Path
from utils import chunk_text, build_faiss_index_from_embeddings
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# -----------------------------
# Load environment variables
# -----------------------------
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parents[0]
load_dotenv(ROOT / ".env")

HF_TOKEN = os.getenv("HF_TOKEN")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MODEL_ID = os.getenv("MODEL_ID", "gpt2")  # replace with any public HF model

# -----------------------------
# Initialize embedding model
# -----------------------------
os.environ["HF_HOME"] = "./hf_cache"  # optional: custom cache
embedder = SentenceTransformer(
    EMBED_MODEL,
    use_auth_token=HF_TOKEN  # required if private
)

# -----------------------------
# PDF text extraction (no Poppler)
# -----------------------------
from pypdf import PdfReader
import pdfplumber

def extract_text_from_pdf(uploaded_file):
    file_bytes = uploaded_file.read()
    text = ""

    # Try extracting with PyPDF
    reader = PdfReader(io.BytesIO(file_bytes))
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text

    # If no text, use pdfplumber (OCR-free fallback)
    if not text.strip():
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""

    return text.strip()

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="StudyMate PDF QA", layout="wide")
st.title("📚 StudyMate - PDF Question Answering")
st.sidebar.header("Upload PDF Files")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF files",
    type="pdf",
    accept_multiple_files=True,
    key="pdf_uploader_sidebar"
)

if uploaded_files:
    all_text = ""
    for pdf_file in uploaded_files:
        pdf_text = extract_text_from_pdf(pdf_file)
        all_text += pdf_text + "\n"

    # Chunk text for embeddings
    chunks = chunk_text(all_text)

    # Generate embeddings
    embeddings = embedder.encode(
        chunks, convert_to_numpy=True, normalize_embeddings=True
    )

    # Build FAISS index
    faiss_index = build_faiss_index_from_embeddings(embeddings)
    st.sidebar.success(f"Processed {len(chunks)} text chunks from uploaded PDFs.")

    # Query input
    query = st.text_input("Ask a question about your PDFs:")
    if query:
        query_embedding = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        k = 5
        distances, indices = faiss_index.search(query_embedding, k)

        # Retrieve top matching chunks
        retrieved_chunks = [chunks[i] for i in indices[0]]
        context = "\n".join(retrieved_chunks)

        # Generate answer via Hugging Face InferenceClient
        try:
            from huggingface_hub import InferenceClient
            client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)

            with st.spinner("Thinking..."):
                response = client.text_generation(
                    prompt=f"Answer the following question based on the context:\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:",
                    max_new_tokens=300,
                    temperature=0.2
                )

            # Parse response
            if isinstance(response, list) and response and isinstance(response[0], dict):
                answer = response[0].get("generated_text", "")
            else:
                answer = str(response)

            st.subheader("Answer")
            st.write(answer.strip())

        except Exception as e:
            st.error(f"Error generating answer: {str(e)}")
