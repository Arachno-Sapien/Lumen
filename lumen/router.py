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
    "guide",
    "teach",
    "remember",
    "recall",
    "list_facts",
    "forget",
    "remind",
    "list_reminders",
    "stop_looking",
    "help",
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
    "Classify the user's spoken request for a local voice+camera assistant into one action and arg.\n"
    "Actions:\n"
    "- look: visual question about what the camera currently sees (a room, table, person, food, object state). arg = full user text.\n"
    "- read_text: read or transcribe printed/written text in front of the camera (a label, sign, receipt, tag, screen, carton, instructions). arg = \"\".\n"
    "- find_object: help locate a physical item in the room (e.g. keys, remote, wallet, scissors, mug). arg = object name.\n"
    "- remember: explicit instruction to save a new fact or note for later. arg = fact to save.\n"
    "- chat: general knowledge, geography, recipes, recommendations, stories/poems, definitions, or questions about past conversations. arg = full user text.\n"
    "Distinguish physical camera/room requests from general conversation:\n"
    "- Places in the world ('Where is the train station?'), web lookups ('look up X'), recommendations ('find me a book'), "
    "creative reading ('read me a story'), comparisons ('spot the difference'), or asking 'do you remember' / 'remember when' are chat.\n"
    "Examples:\n"
    "User: What colour is this shirt? -> {\"action\": \"look\", \"arg\": \"What colour is this shirt?\"}\n"
    "User: Is there a cup on the counter? -> {\"action\": \"look\", \"arg\": \"Is there a cup on the counter?\"}\n"
    "User: What does this pill bottle say? -> {\"action\": \"read_text\", \"arg\": \"\"}\n"
    "User: Read me a bedtime story. -> {\"action\": \"chat\", \"arg\": \"Read me a bedtime story.\"}\n"
    "User: Help me locate the scissors. -> {\"action\": \"find_object\", \"arg\": \"scissors\"}\n"
    "User: Where is the closest pharmacy? -> {\"action\": \"chat\", \"arg\": \"Where is the closest pharmacy?\"}\n"
    "User: Find me a good mystery novel. -> {\"action\": \"chat\", \"arg\": \"Find me a good mystery novel.\"}\n"
    "User: Keep in mind that I parked on level three. -> {\"action\": \"remember\", \"arg\": \"I parked on level three\"}\n"
    "User: Do you remember my email address? -> {\"action\": \"chat\", \"arg\": \"Do you remember my email address?\"}\n"
    "User: Why is the sky blue? -> {\"action\": \"chat\", \"arg\": \"Why is the sky blue?\"}"
)


def _strip_punct(s: str) -> str:
    return s.strip().rstrip(".,!?;:")


def _extract_object(text: str) -> str:
    m = re.search(
        r"\bmy\s+(.+?)(?:\s+(?:is|are|went|here|around(?:\s+here)?|anywhere|somewhere\b.*|on\s+the\b.*|for\s+me|right\s+now))?[?.!,]*$",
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


# Narrow, high-precision rules. Ambiguous inputs fall through to llm_route.
_RULES: list[tuple[re.Pattern[str], str, Callable[[str], str]]] = [
    (
        re.compile(r"\b(?:stop\s+(?:looking|watching)|(?:turn\s+off|close|switch\s+off)\s+(?:the|your)\s+camera)\b", re.I),
        "stop_looking",
        _const(""),
    ),
    # Pause / resume before stop so "stop listening" routes to pause.
    (
        re.compile(
            r"\b(?:pause|stop)\s+listening\b|\bmute\s+yourself\b|\bgo\s+to\s+sleep\b|"
            r"\bsleep\s+now\b|\bstand\s+by\b|\bpause\s+for\s+a\s+bit\b|\btake\s+a\s+break\s+from\s+listening\b",
            re.I,
        ),
        "pause",
        _const(""),
    ),
    (
        re.compile(
            r"\bresume(?:\s+listening)?\b|\bunpause\b|\bwake\s+up\b|\bstart\s+listening\b|"
            r"\byou\s+can\s+listen\b|\blisten\s+again\b|\bcome\s+back\s+online\b",
            re.I,
        ),
        "resume",
        _const(""),
    ),
    (
        re.compile(
            r"^\s*(?:(?:ok|okay|alright|hey|please|never\s+mind|enough)[,.\s]+)*"
            r"(?:stop(?:\s+talking|\s+now)?|be\s+quiet(?:\s+please)?|cancel\s+that|shut\s+up|hush|quit\s+speaking)[.!?\s]*$",
            re.I,
        ),
        "stop",
        _const(""),
    ),
    # Time fast path: whole sentence must ask for the current clock time.
    (
        re.compile(
            r"^\s*(?:(?:got\s+a\s+minute|excuse\s+me|hey|ok|okay|please)[,?.\s]+)*"
            r"(?:(?:can\s+you\s+|could\s+you\s+)?(?:tell\s+me|check)\s+(?:the\s+time(?:\s+now)?|the\s+clock(?:\s+for\s+me)?)|"
            r"(?:do\s+you\s+know\s+)?what(?:'s|\s+is)\s+the\s+time(?:\s+(?:now|right\s+now|please))?|"
            r"(?:do\s+you\s+know\s+)?what\s+time\s+(?:is\s+it|it\s+is)(?:\s+(?:now|right\s+now))?|"
            r"current\s+time(?:\s+please)?|the\s+time|got\s+the\s+time|how\s+late\s+is\s+it|time\s+check)[.?\s!]*$",
            re.I,
        ),
        "time",
        _const(""),
    ),
    # Date fast path.
    (
        re.compile(
            r"^\s*(?:(?:hey|ok|okay|please)[,?.\s]+)*"
            r"(?:what(?:'s|\s+is)\s+today(?:'s\s+date)?|what\s+day\s+is\s+(?:it\s+)?today|"
            r"today'?s\s+date|what(?:'s|\s+is)\s+the\s+date(?:\s+today)?|tell\s+me\s+the\s+date|"
            r"(?:give\s+me\s+)?(?:today'?s|the\s+current)\s+date|current\s+date(?:\s+please)?|"
            r"(?:what|which)\s+day\s+(?:is\s+it|of\s+the\s+(?:week|month)\s+is\s+it)|"
            r"what\s+month\s+and\s+day\s+is\s+it|is\s+today\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))[.?\s!]*$",
            re.I,
        ),
        "date",
        _const(""),
    ),
    (
        re.compile(
            r"^\W*(?:what\s+(?:else\s+)?(?:can|do)\s+you\s+do|what\s+can\s+you\s+help\s+(?:me\s+)?with|what\s+can\s+i\s+(?:say|ask)(?:\s+you)?|"
            r"(?:what\s+)?(?:are|were|of)\s+(?:your\s+)?(?:capabilities|features|abilities|skills)|how\s+do\s+i\s+use\s+(?:you|this))\W*$",
            re.I,
        ),
        "help",
        _const(""),
    ),
    (
        re.compile(r"\b(?:guide\s+me\s+to|keep\s+looking\s+for|tell\s+me\s+when\s+you\s+see|help\s+me\s+reach)\s+\S", re.I),
        "guide",
        _extract_after(r"(?:guide\s+me\s+to|keep\s+looking\s+for|tell\s+me\s+when\s+you\s+see|help\s+me\s+reach)\s+(?:my\s+|the\s+|a\s+)?(.+)$"),
    ),
    (
        re.compile(r"^\W*(?:this\s+is|these\s+are|learn|learn\s+what)\s+my\s+\S", re.I),
        "teach",
        _extract_after(r"\bmy\s+(.+?)(?:\s+looks?\s+like)?\W*$"),
    ),
    # Reminders and stored notes. Questions about a memory come before the rule that saves one.
    (re.compile(r"\b(?:what|which|list|read|any|tell)\b.*\breminders\b", re.I), "list_reminders", _const("")),
    (
        re.compile(r"^\W*(?:please\s+)?(?:(?:can|could)\s+you\s+)?(?:remind\s+me|(?:set|make|add|create)\s+(?:a|me\s+a)\s+reminder)\b"
                   r"|^\W*(?:\w+\s+)?a\s+reminder\s+(?:for|in|at|to)\b", re.I),  # "Set" is often heard as "Be" or "Said"
        "remind",
        _full,
    ),
    (
        re.compile(r"\bwhat\s+do\s+you\s+remember\W*$|\b(?:list|read|what\s+are)\s+(?:me\s+)?(?:all\s+)?my\s+notes\b", re.I),
        "list_facts",
        _const(""),
    ),
    (re.compile(r"^\W*remember\s+when\b|\bdo\s+you\s+remember\s+when\s+we\b", re.I), "chat", _full),
    (
        re.compile(
            r"^\W*(?:do|did|can)\s+you\s+(?:still\s+)?remember\b|\bwhat\s+do\s+you\s+remember\s+about\b|"
            r"^\W*(?:what|when|who)(?:'s|\s+is|\s+are|\s+was)\s+my\b|^\W*where\s+did\s+i\s+park\b",
            re.I,
        ),
        "recall",
        _full,
    ),
    (
        re.compile(r"^\W*(?:please\s+)?forget\s+(?!it\b)\S", re.I),
        "forget",
        _extract_after(r"forget\s+(?:about\s+)?(.+)$"),
    ),
    # Remember: instruction at start (excluding questions/stories) or trailing ", remember (it|that)".
    (
        re.compile(
            r"^\s*(?:please\s+)?(?:remember(?:\s+that)?(?!\s+(?:when|what|where|why|how|who)\b)|"
            r"don'?t\s+forget(?:\s+that)?|(?:make\s+a\s+)?note(?:\s+that|\s*:)|"
            r"keep\s+in\s+mind(?:\s+that)?|save\s+(?:this|that)\s*:?)\s+",
            re.I,
        ),
        "remember",
        _extract_after(
            r"^\s*(?:please\s+)?(?:remember(?:\s+that)?|don'?t\s+forget(?:\s+that)?|"
            r"(?:make\s+a\s+)?note(?:\s+that|\s*:)|keep\s+in\s+mind(?:\s+that)?|save\s+(?:this|that)\s*:?)\s+(.+)$"
        ),
    ),
    (
        re.compile(r"^.+,\s*remember\s+(?:it|that)[.!\s]*$", re.I),
        "remember",
        _extract_after(r"^(.+?),\s*remember\s+(?:it|that)[.!\s]*$"),
    ),
    # Read text: physical text targets or explicit "read this".
    (
        re.compile(
            r"\b(?:read\s+(?:me\s+)?(?:the\s+|this\s+)?(?:label|sign|letter|expiry|page|text|ingredients|bottle|box|card|receipt|instructions|price|tag)|"
            r"read\s+this(?:\s+(?:for\s+me|aloud|out\s+loud))?[.?\s!]*$|transcribe\s+this|"
            r"what\s+(?:does|is)\s+(?:this|the)\s+(?:letter|bottle|pill\s+bottle|screen|card|paper|label|sign|tag)\s+(?:say|written)|"
            r"what(?:'s|\s+is)\s+(?:written|printed)\s+on\b)",
            re.I,
        ),
        "read_text",
        _const(""),
    ),
    # Find object: personal belongings only ("my ...").
    (
        re.compile(
            r"\b(?:where\s+did\s+i\s+(?:leave|put)\s+my|where(?:'s|\s+is|\s+are)\s+my\b|"
            r"have\s+you\s+(?:seen|spotted)\s+my\b|(?:help\s+me\s+|can\s+you\s+)?(?:find|locate|look\s+for)\s+my\b|"
            r"\bwhere\s+my\s+\w+(?:\s+\w+)?\s+(?:is|are|went)\b|\bfind\s+my\b|\bspot\s+my\b|\bis\s+my\b.*\b(?:here|around|anywhere|somewhere|on\s+the)\b)",
            re.I,
        ),
        "find_object",
        _extract_object,
    ),
    # Explicit visual scene questions.
    (
        re.compile(
            r"^\W*(?:what\s+(?:are\s+you\s+looking\s+at|(?:do|can)\s+you\s+see)|what(?:'s|\s+is)\s+this|(?:can|do)\s+you\s+see\s+this)"
            r"(?:\s+(?:right\s+)?(?:now|here))?\W*$",
            re.I,
        ),
        "look",
        _full,
    ),
    (
        re.compile(
            r"\b(?:in\s+front\s+of\s+me|what\s+am\s+i\s+holding|what\s+colou?r\s+is\s+this|"
            r"describe\s+(?:the\s+scene|what\s+you\s+see)|look\s+at\s+this|"
            r"does\s+this\s+\w+\s+look\s+\w+|(?:is\s+it\s+safe\s+to|can\s+i)\s+(?:cross|walk|step|sit)|in\s+my\s+way|what\s+does\s+my\s+desk\s+look\s+like)\b",
            re.I,
        ),
        "look",
        _full,
    ),
]


def rule_route(text: str) -> Route | None:
    """Match text against deterministic keyword rules, returning None if unmatched."""
    clean = re.sub(r"\bto-day\b", "today", text.strip(), flags=re.I)  # a Moonshine spelling
    if not clean:
        return None
    for pattern, action, extractor in _RULES:
        if pattern.search(clean):
            return Route(action, extractor(clean))
    return None


async def llm_route(text: str, client: httpx.AsyncClient, model: str, keep_alive: int | str = -1) -> Route:
    """Classify an unmatched utterance using Ollama constrained JSON output."""
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": _ROUTER_SYSTEM},
            {"role": "user", "content": text},
        ],
        "stream": False,
        "keep_alive": keep_alive,  # left out, Ollama would unload the model five minutes later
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


async def route(text: str, client: httpx.AsyncClient, model: str, keep_alive: int | str = -1) -> Route:
    """Route an utterance using keyword rules first, then LLM JSON fallback."""
    matched = rule_route(text)
    if matched is not None:
        return matched
    return await llm_route(text, client, model, keep_alive)
