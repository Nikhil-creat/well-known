"""Unified async client for Groq, Gemini and Anthropic (free-tier friendly)."""
import os
import httpx

TIMEOUT = httpx.Timeout(45.0, connect=10.0)
ORDER = ["groq", "gemini", "anthropic"]


def key_for(provider: str) -> str:
    return os.getenv(f"{provider.upper()}_API_KEY", "").strip()


def available() -> dict:
    return {p: bool(key_for(p)) for p in ORDER}


async def _groq(messages, system):
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    async with httpx.AsyncClient(timeout=TIMEOUT) as c:
        r = await c.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key_for('groq')}"},
            json={"model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                  "messages": msgs, "temperature": 0.4},
        )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


async def _gemini(messages, system):
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user",
         "parts": [{"text": m["content"]}]} for m in messages
    ]
    body = {"contents": contents}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    async with httpx.AsyncClient(timeout=TIMEOUT) as c:
        r = await c.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key_for("gemini")},
            json=body,
        )
    r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


async def _anthropic(messages, system):
    body = {"model": os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"),
            "max_tokens": 1024, "messages": messages}
    if system:
        body["system"] = system
    async with httpx.AsyncClient(timeout=TIMEOUT) as c:
        r = await c.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key_for("anthropic"),
                     "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json=body,
        )
    r.raise_for_status()
    return "".join(b.get("text", "") for b in r.json()["content"])


_IMPL = {"groq": _groq, "gemini": _gemini, "anthropic": _anthropic}


async def complete(messages, system="", provider="auto"):
    """Returns (text, provider_used). 'auto' tries every configured provider in order."""
    candidates = ORDER if provider == "auto" else [provider]
    errors = []
    for p in candidates:
        if p not in _IMPL or not key_for(p):
            continue
        try:
            return await _IMPL[p](messages, system), p
        except Exception as e:  # fall through to next provider
            errors.append(f"{p}: {e}")
    if errors:
        raise RuntimeError("All providers failed -> " + " | ".join(errors))
    raise LookupError("no_key")
