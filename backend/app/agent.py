"""Small ReAct agent: the LLM picks tools (JSON), we execute them, loop until final."""
import ast, json, operator, re
from datetime import datetime, timezone
from . import providers, rag

MAX_STEPS = 5
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
       ast.Mod: operator.mod}

SYSTEM = """You are an autonomous agent. Solve the user's goal using tools.
Tools:
- rag_search: input is a search query; searches the knowledge base.
- calculator: input is a math expression like (12*7)/3.
- current_time: input is ignored; returns the UTC time.
Reply with ONLY one JSON object per turn, no markdown:
{"thought": "...", "action": "rag_search|calculator|current_time", "input": "..."}
or, when done:
{"thought": "...", "final": "answer for the user"}"""


def calc(expr: str) -> str:
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                raise ValueError("exponent too large")
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    return str(ev(ast.parse(expr, mode="eval").body))


def run_tool(action, inp):
    if action == "rag_search":
        hits = rag.search(inp, 3)
        return "\n".join(f"[{h['title']}] {h['text']}" for h in hits) or "no results"
    if action == "calculator":
        try:
            return calc(inp)
        except Exception as e:
            return f"error: {e}"
    if action == "current_time":
        return datetime.now(timezone.utc).isoformat(timespec="seconds")
    return "unknown tool"


def _parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"final": text.strip()}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {"final": text.strip()}


async def run(goal: str, provider: str = "auto"):
    messages = [{"role": "user", "content": goal}]
    trace, used = [], None
    for step in range(1, MAX_STEPS + 1):
        text, used = await providers.complete(messages, SYSTEM, provider)
        obj = _parse(text)
        if "final" in obj:
            trace.append({"step": step, "thought": obj.get("thought", ""), "final": obj["final"]})
            return {"answer": obj["final"], "trace": trace, "provider": used}
        action, inp = obj.get("action", ""), str(obj.get("input", ""))
        obs = run_tool(action, inp)
        trace.append({"step": step, "thought": obj.get("thought", ""), "action": action,
                      "input": inp, "observation": obs[:600]})
        messages.append({"role": "assistant", "content": json.dumps(obj)})
        messages.append({"role": "user", "content": f"Observation: {obs}"})
    return {"answer": "Stopped: step limit reached.", "trace": trace, "provider": used}


def offline(goal: str):
    """No API key configured: still show the tool loop with a deterministic plan."""
    hits = rag.search(goal, 2)
    trace = [{"step": 1, "thought": "No LLM key set; retrieving context directly.",
              "action": "rag_search", "input": goal,
              "observation": "\n".join(h["text"] for h in hits) or "no results"}]
    ans = hits[0]["text"] if hits else "No knowledge found. Add a key in .env for full agent reasoning."
    return {"answer": ans, "trace": trace, "provider": "offline"}
