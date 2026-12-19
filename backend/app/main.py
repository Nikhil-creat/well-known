import os
from typing import List, Optional, Literal
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from . import providers, rag, agent, cnn

app = FastAPI(title="FreeLLMAPI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")],
    allow_methods=["*"], allow_headers=["*"],
)

Provider = Literal["auto", "groq", "gemini", "anthropic"]


class Msg(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatReq(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    provider: Provider = "auto"
    use_rag: bool = True
    history: List[Msg] = []


class AgentReq(BaseModel):
    goal: str = Field(min_length=1, max_length=2000)
    provider: Provider = "auto"


class IngestReq(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1, max_length=200_000)


@app.get("/api/health")
def health():
    return {"status": "online", "providers": providers.available()}


@app.post("/api/chat")
async def chat(req: ChatReq):
    sources = rag.search(req.message, 3) if req.use_rag else []
    system = "You are FreeLLMAPI's assistant. Be concise and accurate."
    if sources:
        ctx = "\n\n".join(f"[{s['title']}] {s['text']}" for s in sources)
        system += f"\n\nUse this knowledge base context when relevant and mention the source title:\n{ctx}"
    msgs = [m.model_dump() for m in req.history[-10:]] + [{"role": "user", "content": req.message}]
    try:
        text, used = await providers.complete(msgs, system, req.provider)
    except LookupError:
        text = ("No API key configured for this provider, so here is the best matching knowledge:\n\n"
                + (sources[0]["text"] if sources else "Nothing found. Add a key in .env."))
        used = "offline"
    except Exception as e:
        raise HTTPException(502, str(e))
    return {"reply": text, "provider": used, "sources": sources}


@app.post("/api/agent")
async def run_agent(req: AgentReq):
    try:
        return await agent.run(req.goal, req.provider)
    except LookupError:
        return agent.offline(req.goal)
    except Exception as e:
        raise HTTPException(502, str(e))


@app.get("/api/rag/docs")
def rag_docs():
    return {"docs": rag.docs()}


@app.post("/api/rag/ingest")
def rag_ingest(req: IngestReq):
    return {"title": req.title, "chunks": rag.add(req.title, req.text)}


@app.get("/api/rag/search")
def rag_search(q: str, k: int = 3):
    return {"results": rag.search(q, max(1, min(k, 10)))}


@app.post("/api/vision")
async def vision(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, "Image too large (max 8MB)")
    try:
        return cnn.analyze(data)
    except Exception as e:
        raise HTTPException(400, f"Could not read image: {e}")
