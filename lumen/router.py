"""Rule-first request router with constrained JSON-schema LLM fallback."""

import json
import re
from typing import Callable, NamedTuple

import httpx


class Route(NamedTuple):
    action: str
    arg: str


ACTIONS = (
    "stop",
    "pause",
    "resume",
    "time",
    "date",
    "look",
    "read_text",
    "find_object",
    "remember",
    "chat",
)

_LLM_ACTIONS = ("look", "read_text", "find_object", "remember", "chat")

_ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(_LLM_ACTIONS)},
        "arg": {"type": "string"},
    },
    "required": ["action", "arg"],
    "additionalProperties": False,
}

_ROUTER_SYSTEM = (
    "Classify the user's spoken request into exactly one action and argument.\n"
    "Actions:\n"
    "- look: visual question about the camera scene or an object's appearance/state. arg = full user text.\n"
    "- read_text: read or transcribe text on a bottle, sign, label, letter, receipt, screen, or page. arg = \"\".\n"
    "- find_object: locate a physical object (e.g. keys, wallet, glasses, cup). arg = object name.\n"
    "- remember: store a fact or note for later. arg = fact to remember.\n"
    "- chat: general knowledge, conversation, or anything not needing camera or memory. arg = full user text.\n"
    "Examples:\n"
    "User: What colour is this shirt? -> {\"action\": \"look\", \"arg\": \"What colour is this shirt?\"}\n"
    "User: Does this milk look spoiled? -> {\"action\": \"look\", \"arg\": \"Does this milk look spoiled?\"}\n"
    "User: What does this pill bottle say? -> {\"action\": \"read_text\", \"arg\": \"\"}\n"
    "User: Have you spotted my umbrella? -> {\"action\": \"find_object\", \"arg\": \"umbrella\"}\n"
    "User: Keep in mind that I parked on level three. -> {\"action\": \"remember\", \"arg\": \"I parked on level three\"}\n"
    "User: Why is the sky blue? -> {\"action\": \"chat\", \"arg\": \"Why is the sky blue?\"}"
)


def _strip_punct(s: str) -> str:
    return s.strip().rstrip(".,!?;:")


def _extract_object(text: str) -> str:
    m = re.search(
        r"\b(?:my|the|a|an)\s+(.+?)(?:\s+(?:is|are|for me|anywhere|around here|right now))?[?.!,]*$",
        text.strip(),
        re.IGNORECASE,
    )
    if m:
        return _strip_punct(m.group(1))
    return _strip_punct(text)


def _extract_after(pattern: str) -> Callable[[str], str]:
    rx = re.compile(pattern, re.IGNORECASE)

    def _fn(text: str) -> str:
        m = rx.search(text.strip())
        return _strip_punct(m.group(1)) if m else _strip_punct(text)

    return _fn


def _const(val: str) -> Callable[[str], str]:
    return lambda _text: val


def _full(text: str) -> str:
    return text.strip()


# Ordered list of (compiled regex, action, arg-extractor). First match wins.
_RULES: list[tuple[re.Pattern[str], str, Callable[[str], str]]] = [
    # Pause / resume before stop so "stop listening" routes to pause.
    (re.compile(r"\b(?:pause|stop)\s+listening\b|\bmute\s+yourself\b|\bgo\s+to\s+sleep\b|\bsleep\s+now\b|\bstand\s+by\b|\bpause\s+for\s+a\s+bit\b|\btake\s+a\s+break\s+from\s+listening\b", re.I), "pause", _const("")),
    (re.compile(r"\bresume(?:\s+listening)?\b|\bunpause\b|\bwake\s+up\b|\bstart\s+listening\b|\byou\s+can\s+listen\b|\blisten\s+again\b|\bcome\s+back\s+online\b", re.I), "resume", _const("")),
    (re.compile(r"^\s*(?:please\s+|never\s+mind[,\s]+|enough[,\s]+)?(?:stop(?:\s+talking|\s+now)?|be\s+quiet(?:\s+please)?|cancel\s+that|shut\s+up|hush|quit\s+speaking)[.!?\s]*$", re.I), "stop", _const("")),
    # Time and date fast paths.
    (re.compile(r"\b(?:what(?:'s|\s+is)\s+the\s+time|what\s+time\s+is\s+it|tell\s+me\s+the\s+time|current\s+time|got\s+the\s+time|check\s+the\s+clock|how\s+late\s+is\s+it|time\s+check)\b", re.I), "time", _const("")),
    (re.compile(r"\b(?:today'?s\s+date|what(?:'s|\s+is)\s+the\s+date|tell\s+me\s+the\s+date|current\s+date|what\s+day\s+(?:is\s+it|of\s+the\s+(?:week|month))|which\s+day\s+of\s+the\s+week|month\s+and\s+day|is\s+today\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", re.I), "date", _const("")),
    # Remember.
    (re.compile(r"\b(?:remember(?:\s+that)?|don'?t\s+forget(?:\s+that)?|(?:please\s+|make\s+a\s+)?note\s+that|keep\s+in\s+mind(?:\s+that)?|save\s+this\s*:)\s+", re.I), "remember", _extract_after(r"(?:remember(?:\s+that)?|don'?t\s+forget(?:\s+that)?|(?:please\s+|make\s+a\s+)?note\s+that|keep\s+in\s+mind(?:\s+that)?|save\s+this\s*:)\s+(.+)$")),
    # Read text before look/find so "read the label..." doesn't hit look.
    (re.compile(r"\b(?:read\s+(?:the\s+|this\s+)?(?:label|sign|letter|expiry|page|text|ingredients|bottle|box|card|receipt)|transcribe\s+this|what\s+(?:does|is)\s+(?:this|the)\s+(?:letter|bottle|pill\s+bottle|screen|card|paper)\s+(?:say|written)|what(?:'s|\s+is)\s+(?:written|printed)\s+on\b)", re.I), "read_text", _const("")),
    # Find object.
    (re.compile(r"\b(?:where\s+did\s+i\s+(?:leave|put)|where\s+(?:is|are)|(?:can\s+you\s+|help\s+me\s+)?(?:find|locate)|look\s+for|spot|have\s+you\s+spotted|do\s+you\s+see\b.*\banywhere|is\s+(?:my|the)\b.*\baround\s+here)\b", re.I), "find_object", _extract_object),
    # Explicit visual scene questions.
    (re.compile(r"\b(?:in\s+front\s+of\s+me|what\s+am\s+i\s+holding|what\s+colou?r\s+is\s+this|describe\s+the\s+scene|look\s+at\s+this|does\s+this\s+.+\s+look|what\s+does\s+my\s+desk\s+look\s+like)\b", re.I), "look", _full),
]


def rule_route(text: str) -> Route | None:
    """Match text against deterministic keyword rules, returning None if unmatched."""
    clean = text.strip()
    if not clean:
        return None
    for pattern, action, extractor in _RULES:
        if pattern.search(clean):
            return Route(action, extractor(clean))
    return None


async def llm_route(text: str, client: httpx.AsyncClient, model: str) -> Route:
    """Classify an unmatched utterance using Ollama constrained JSON output."""
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": _ROUTER_SYSTEM},
            {"role": "user", "content": text},
        ],
        "stream": False,
        "format": _ROUTE_SCHEMA,
        "options": {"temperature": 0, "num_predict": 40, "num_ctx": 4096},
    }
    url = "/api/chat" if str(client.base_url) else "http://127.0.0.1:11434/api/chat"
    try:
        resp = await client.post(url, json=body)
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        data = json.loads(content)
        action = data.get("action")
        if action not in _LLM_ACTIONS:
            return Route("chat", text)
        arg = str(data.get("arg") or "").strip()
        if action == "read_text":
            arg = ""
        elif action in ("look", "chat") and not arg:
            arg = text.strip()
        return Route(action, arg)
    except (httpx.HTTPError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return Route("chat", text)


async def route(text: str, client: httpx.AsyncClient, model: str) -> Route:
    """Route an utterance using keyword rules first, then LLM JSON fallback."""
    matched = rule_route(text)
    if matched is not None:
        return matched
    return await llm_route(text, client, model)
