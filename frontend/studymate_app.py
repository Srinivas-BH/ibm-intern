import os
import requests
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from utils import extract_text_from_pdf, chunk_text, embed_chunks, build_faiss_index_from_embeddings

# Load env
load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Initialize embedder
embedder = SentenceTransformer(EMBED_MODEL)

# Streamlit UI
st.set_page_config(page_title="StudyMate PDF QA", layout="wide")
st.title("📚 StudyMate - PDF Question Answering")

uploaded_files = st.sidebar.file_uploader ("Upload PDF files", type="pdf", accept_multiple_files=True)

if uploaded_files:
    all_text = ""
    for pdf in uploaded_files:
        all_text += extract_text_from_pdf(pdf) + "\n"

    chunks = chunk_text(all_text)
    embeddings = embed_chunks(chunks, embedder)
    faiss_index = build_faiss_index_from_embeddings(embeddings)

    st.sidebar.success(f"Processed {len(chunks)} chunks from PDFs.")

    query = st.text_input("Ask a question about your PDFs:")
    if query:
        query_embedding = embed_chunks([query], embedder)
        distances, indices = faiss_index.search(query_embedding, k=5)
        retrieved_chunks = [chunks[i] for i in indices[0]]

        with st.spinner("Thinking..."):
            try:
                res = requests.post(
                    f"{BACKEND_URL}/generate",
                    json={"question": query, "contexts": retrieved_chunks}
                )
                if res.status_code == 200:
                    st.subheader("Answer")
                    st.write(res.json()["answer"])
                else:
                    st.error(f"Backend error: {res.text}")
            except Exception as e:
                st.error(f"Request failed: {str(e)}") 
