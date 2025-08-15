import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from typing import List
from backend import utils

app = FastAPI(title="StudyMate Backend")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory document store
_STORE = {
    "chunks": [],
    "index": None,
    "ready": False
}

class AskPayload(BaseModel):
    question: str
    top_k: int = 3

@app.get("/")
async def root():
    return {"message": "StudyMate Backend is running"}

@app.get("/healthz")
async def health_check():
    return {
        "status": "ok",
        "ready": _STORE["ready"],
        "model": "local",
        "embedder": "tfidf"
    }

@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        # Read PDF with 10MB limit
        content = await file.read(10 * 1024 * 1024)
        
        # Process in background threads
        text = await run_in_threadpool(utils.extract_text_from_pdf, content)
        chunks = await run_in_threadpool(utils.chunk_text, text)
        
        # Update vocabulary with document text
        await run_in_threadpool(utils.embedder.fit, chunks)
        
        # Create embeddings and index
        embeddings = await run_in_threadpool(utils.embedder.encode, chunks, True)
        index = await run_in_threadpool(utils.build_faiss_index, embeddings)
        
        _STORE.update({
            "chunks": chunks,
            "index": index,
            "ready": True
        })
        
        return {
            "status": "success",
            "chunks": len(chunks),
            "avg_chunk_size": sum(len(c) for c in chunks) // len(chunks) if chunks else 0
        }
        
    except Exception as e:
        raise HTTPException(500, detail=str(e))

@app.post("/ask_question")
async def ask_question(payload: AskPayload):
    if not _STORE["ready"]:
        raise HTTPException(400, detail="Upload a PDF first")
    
    try:
        # Find relevant chunks
        contexts, scores = await run_in_threadpool(
            utils.find_relevant_chunks,
            payload.question,
            _STORE["index"],
            _STORE["chunks"],
            payload.top_k
        )
        
        # Generate answer
        answer, meta = await run_in_threadpool(
            utils.generate_answer,
            payload.question,
            contexts
        )
        
        return {
            "answer": answer,
            "sources": [{"chunk": c, "score": float(s)} for c, s in zip(contexts, scores)],
            "meta": meta
        }
        
    except Exception as e:
        raise HTTPException(500, detail=str(e))