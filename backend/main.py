import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
from huggingface_hub import InferenceClient

# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_ID = os.getenv("MODEL_ID", "ibm-granite/granite-1b-instruct")

# FastAPI app
app = FastAPI(title="StudyMate Granite Backend", version="1.0.0")

# Allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for local testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response Models
class GenerateRequest(BaseModel):
    question: str = Field(..., description="User question")
    contexts: List[str] = Field(..., description="Top retrieved chunks")
    max_tokens: int = 256
    temperature: float = 0.2
    top_p: float = 0.95

class GenerateResponse(BaseModel):
    answer: str
    model: str = MODEL_ID

# Hugging Face Client
_client = None
def get_client():
    global _client
    if _client is None:
        if not HF_TOKEN:
            return None
        try:
            _client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)
        except Exception as e:
            print("[backend] Failed to initialize InferenceClient:", e)
            return None
    return _client

def build_prompt(contexts, question):
    cblock = "\n\n".join([f"[{i+1}] {c}" for i, c in enumerate(contexts)])
    return (
        "You are StudyMate, an academic assistant. Answer ONLY using the provided CONTEXT. "
        "If the answer is not in the context, say you don't know. Cite supporting snippets with bracket numbers like [1], [2].\n\n"
        f"CONTEXT:\n{cblock}\n\nQUESTION:\n{question}\n\n"
        "Keep the answer concise (3-8 sentences). Include citations like [1] when using context."
    )

@app.get("/healthz")
def healthz():
    return {
        "status": "ok" if HF_TOKEN else "no_token",
        "model": MODEL_ID,
        "hf_token_configured": bool(HF_TOKEN)
    }

@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    client = get_client()
    if client is None:
        raise HTTPException(status_code=500, detail="HF_TOKEN not configured or InferenceClient failed.")

    prompt = build_prompt(req.contexts, req.question)
    try:
        out = client.text_generation(
            prompt,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            return_full_text=False
        )

        answer = out if isinstance(out, str) else (
            out[0].get("generated_text", "") if isinstance(out, list) and out else getattr(out, "generated_text", "")
        )

        if not answer.strip():
            raise HTTPException(status_code=502, detail="Empty response from model.")

        return GenerateResponse(answer=answer.strip(), model=MODEL_ID)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation error: {repr(e)}")
