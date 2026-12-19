"""Dependency-light RAG: chunking + TF-IDF vectors + cosine similarity, persisted to JSON."""
import json, math, re, threading
from collections import Counter
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent / "data" / "store.json"
_lock = threading.Lock()
_TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were will with you your".split())

SEED = [
    ("FreeLLMAPI overview", "FreeLLMAPI is a futuristic 3D AI platform. It exposes one unified API in front of Groq, Google Gemini and Anthropic Claude so developers can use free-tier keys and switch providers with a single parameter. Auto mode falls back to the next provider when one fails or is rate limited."),
    ("RAG pipeline", "The retrieval augmented generation pipeline splits documents into overlapping chunks, builds TF-IDF vectors and ranks chunks by cosine similarity. The top chunks are injected into the system prompt so the model answers from your own knowledge base. Upload new text in the RAG tab."),
    ("Agent loop", "The agent uses a ReAct style loop. At each step the model returns JSON choosing a tool: rag_search, calculator or current_time, or a final answer. The loop is capped at five steps and the full reasoning trace is returned to the UI."),
    ("CNN vision", "The vision endpoint runs a convolutional neural network. With PyTorch installed it uses a pretrained MobileNetV3 and returns top five ImageNet labels. Without PyTorch it uses a NumPy convolution fallback that reports edge, brightness and colour statistics."),
    ("Deployment", "Run docker compose up --build. Nginx serves the Vite built frontend on port 8080 and proxies /api to the FastAPI backend on port 8000. Put your keys in the .env file first."),
]


def _tokens(text):
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


def _chunk(text, size=700, overlap=120):
    text = re.sub(r"\s+", " ", text).strip()
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out


def _load():
    if STORE.exists():
        try:
            return json.loads(STORE.read_text())
        except Exception:
            pass
    return {"docs": []}


def _save(data):
    STORE.parent.mkdir(parents=True, exist_ok=True)
    STORE.write_text(json.dumps(data))


def _ensure_seed():
    with _lock:
        d = _load()
        if not d["docs"]:
            for title, text in SEED:
                d["docs"].append({"title": title, "chunks": _chunk(text)})
            _save(d)


def add(title, text):
    _ensure_seed()
    with _lock:
        d = _load()
        d["docs"].append({"title": title, "chunks": _chunk(text)})
        _save(d)
        return len(d["docs"][-1]["chunks"])


def docs():
    _ensure_seed()
    return [{"title": x["title"], "chunks": len(x["chunks"])} for x in _load()["docs"]]


def search(query, k=3):
    _ensure_seed()
    d = _load()
    items = [(doc["title"], c) for doc in d["docs"] for c in doc["chunks"]]
    toks = [Counter(_tokens(c)) for _, c in items]
    n = len(items)
    df = Counter(t for tf in toks for t in tf)
    idf = lambda t: math.log((n + 1) / (df.get(t, 0) + 1)) + 1
    q = Counter(_tokens(query))
    qv = {t: c * idf(t) for t, c in q.items()}
    qn = math.sqrt(sum(v * v for v in qv.values())) or 1
    scored = []
    for (title, chunk), tf in zip(items, toks):
        dv = {t: c * idf(t) for t, c in tf.items()}
        dn = math.sqrt(sum(v * v for v in dv.values())) or 1
        s = sum(v * dv.get(t, 0) for t, v in qv.items()) / (qn * dn)
        if s > 0:
            scored.append({"title": title, "text": chunk, "score": round(s, 4)})
    scored.sort(key=lambda x: -x["score"])
    return scored[:k]
