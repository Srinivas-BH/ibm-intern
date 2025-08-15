import streamlit as st
import requests
import time

# Configuration
BACKEND_URL = "http://localhost:8000"
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

def main():
    st.set_page_config(page_title="StudyMate", layout="wide")
    st.title("📚 StudyMate — PDF Question Answering")

    # PDF Upload Section
    st.header("1. Upload PDF Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF file (max 10MB)",
        type=["pdf"],
        accept_multiple_files=False
    )

    if uploaded_file:
        if uploaded_file.size > MAX_FILE_SIZE:
            st.error("File too large (max 10MB allowed)")
        elif st.button("Process PDF"):
            with st.spinner("Processing PDF..."):
                try:
                    response = requests.post(
                        f"{BACKEND_URL}/upload_pdf",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                        timeout=300
                    )
                    if response.status_code == 200:
                        data = response.json()
                        st.success(f"""
                        ✅ PDF processed successfully!
                        - Chunks created: {data.get('chunks', 0)}
                        - Avg chunk size: {data.get('avg_chunk_size', 0)} chars
                        """)
                    else:
                        st.error(f"Error: {response.text}")
                except Exception as e:
                    st.error(f"Failed to process PDF: {str(e)}")

    # Question Answering Section
    st.header("2. Ask Questions")
    question = st.text_area("Enter your question:", height=100)

    if st.button("Get Answer") and question.strip():
        with st.spinner("Finding answer..."):
            try:
                response = requests.post(
                    f"{BACKEND_URL}/ask_question",
                    json={"question": question, "top_k": 3},
                    timeout=60
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    st.subheader("Answer:")
                    st.write(result.get("answer", "No answer found."))
                    
                    st.subheader("Source Contexts:")
                    for i, source in enumerate(result.get("sources", [])):
                        with st.expander(f"Context {i+1} (Score: {source.get('score', 0):.2f})"):
                            st.write(source.get("chunk", ""))
                else:
                    st.error(f"Error: {response.text}")
            except Exception as e:
                st.error(f"Failed to get answer: {str(e)}")

    # Status Check
    if st.sidebar.button("Check Backend Status"):
        try:
            response = requests.get(f"{BACKEND_URL}/healthz", timeout=5)
            if response.status_code == 200:
                st.sidebar.success("✅ Backend is running")
                st.sidebar.json(response.json())
            else:
                st.sidebar.error(f"Backend error: {response.text}")
        except Exception as e:
            st.sidebar.error(f"Connection failed: {str(e)}")

if __name__ == "__main__":
    main()