import io
import numpy as np
import faiss
import re
from pypdf import PdfReader
from typing import List, Tuple, Dict
from sklearn.feature_extraction.text import TfidfVectorizer

class LocalEmbedder:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=10000,
            ngram_range=(1, 2)
        )
        self.fitted = False

    def fit(self, texts):
        """Train the vectorizer on document texts"""
        self.vectorizer.fit(texts)
        self.fitted = True

    def encode(self, texts, normalize_embeddings=False):
        """Convert texts to embeddings"""
        if not self.fitted:
            self.fit(["default initialization text"])
        
        if isinstance(texts, str):
            texts = [texts]
            
        embeddings = self.vectorizer.transform(texts).toarray()
        if normalize_embeddings:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1
            embeddings = embeddings / norms
        return embeddings.astype(np.float32)

# Initialize embedder
embedder = LocalEmbedder()

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract text from PDF with error handling"""
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        return "\n".join(
            page.extract_text() or "" 
            for page in reader.pages[:50]  # Limit to 50 pages
        )
    except Exception as e:
        raise RuntimeError(f"PDF extraction failed: {e}")

def chunk_text(text: str, chunk_size=1200, overlap=200) -> List[str]:
    """Split text into overlapping chunks"""
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0
    
    for word in words:
        word_length = len(word) + 1  # +1 for space
        if current_length + word_length > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = current_chunk[-overlap:] if overlap else []
            current_length = sum(len(w)+1 for w in current_chunk)
        current_chunk.append(word)
        current_length += word_length
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks

def build_faiss_index(embeddings: np.ndarray):
    """Create FAISS index from embeddings"""
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index

def find_relevant_chunks(
    query: str,
    index,
    chunks: List[str], 
    top_k=3
) -> Tuple[List[str], List[float]]:
    """Find top_k most relevant chunks to query"""
    query_embed = embedder.encode(query, normalize_embeddings=True)
    distances, indices = index.search(query_embed, top_k)
    return (
        [chunks[i] for i in indices[0] if 0 <= i < len(chunks)],
        distances[0].tolist()
    )

def generate_answer(question: str, contexts: List[str]) -> Tuple[str, Dict]:
    """Generate answer from relevant contexts"""
    if not contexts:
        return "No relevant information found in the document.", {"method": "no_context"}
    
    # Find sentences with question keywords
    question_keywords = set(re.findall(r'\w+', question.lower()))
    best_sentences = []
    
    for ctx in contexts:
        for sentence in re.split(r'(?<=[.!?])\s+', ctx):
            common_words = question_keywords & set(re.findall(r'\w+', sentence.lower()))
            if common_words:
                best_sentences.append((len(common_words), sentence))
    
    if best_sentences:
        best_sentences.sort(reverse=True)
        answer = " ".join(s[1] for s in best_sentences[:3])
        return answer, {"method": "keyword_match", "sources_used": len(contexts)}
    
    return contexts[0], {"method": "context_fallback", "sources_used": 1}