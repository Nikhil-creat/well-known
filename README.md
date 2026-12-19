# FreeLLMAPI

Futuristic 3D AI platform: one API over **Groq**, **Gemini** and **Anthropic**, plus a ReAct **agent**, **RAG** and **CNN** vision. Responsive Three.js UI, FastAPI backend, Docker Compose.

## Run with Docker
```bash
cp .env.example .env     # add at least one API key
docker compose up --build
# http://localhost:8080
```
Skip the heavy PyTorch install (NumPy CNN fallback is used): `docker compose build --build-arg INSTALL_CNN=false backend`

## Run locally
```bash
# backend
cd backend && python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # + requirements-cnn.txt for MobileNetV3
export GROQ_API_KEY=...                    # or GEMINI_API_KEY / ANTHROPIC_API_KEY
uvicorn app.main:app --reload
# frontend (new terminal, repo root)
npm install && npm run dev                 # http://localhost:5173 (proxies /api)
```

## API
| Method | Path | Body |
|---|---|---|
| GET | `/api/health` | – |
| POST | `/api/chat` | `{message, provider: auto\|groq\|gemini\|anthropic, use_rag, history}` |
| POST | `/api/agent` | `{goal, provider}` |
| POST | `/api/rag/ingest` | `{title, text}` |
| GET | `/api/rag/search?q=` | – |
| POST | `/api/vision` | multipart `file` |

Interactive docs: `http://localhost:8000/docs` (local backend).

## Notes
- Without any key the app still runs: chat/agent return the best RAG match in "offline" mode.
- Model names are env-configurable (`GROQ_MODEL`, `GEMINI_MODEL`, `ANTHROPIC_MODEL`); free-tier model availability changes, so update them if a provider returns 404.
- Anthropic's API is not generally free; Groq and Gemini have free tiers.
- Never commit `.env`.

## Deploy the frontend to GitHub Pages
The static UI needs a hosted backend: build with `VITE_API_BASE=https://your-backend.example.com/api npm run build` and publish `dist/`. Backend hosts: Render, Railway, Fly.io (use `backend/Dockerfile`).
