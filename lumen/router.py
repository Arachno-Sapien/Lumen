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
    "timer",
    "alarm",
    "time_left",
    "cancel",
    "read_list",
    "repeat",
    "louder",
    "quieter",
    "faster",
    "slower",
    "battery",
    "cannot",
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


_ASK = r"^\W*(?:(?:please|can\s+you|could\s+you|will\s+you|would\s+you|i\s+want\s+you\s+to|okay|ok|now|and)\W+)*"

# Things people ask an assistant for that Lumen can't do. The model would claim it had done them (docs/09, Finding 10).
CANNOT = {
    "emergency": "I can't call for help. If this is an emergency, call 112 or your local emergency number now, or shout for someone near you.",
    "places": "I don't know what's near you. I have no maps and no internet.",
    "play": "I can't play music or videos.",
    "call": "I can't make calls or send messages.",
    "open": "I can't open apps or websites.",
    "online": "I can't look things up online, so I don't know the weather, the news or anything else from today.",
    "switch": "I can't switch lights or other devices on or off.",
    "buy": "I can't order, book or buy anything.",
    "photo": "I don't take or keep photos. Ask me what I see, and I'll look and tell you.",
    "translate": "I only speak English for now, so I can't translate.",
    "stopwatch": "I don't have a stopwatch, but I can set a timer.",
}
_CANNOT = [(re.compile(rx, re.I), key) for rx, key in [
    # First, and never left to the model: it once opened the camera for "I've fallen", and made up a hospital "150 metres ahead".
    (_ASK + r"(?:(?:call|phone|ring|get|send)\s+(?:me\s+|for\s+)?(?:an?\s+|the\s+)?(?:ambulance|police|doctor|fire\s+(?:brigade|service|department)|emergency|help)\b|"
            r"(?:help|somebody|someone)(?:\W+(?:help|me|please|somebody|someone))*\W*$)"
            r"|\bi(?:'ve|\s+have|'m|\s+am|\s+think\s+i(?:'m|\s+am|'ve|\s+have))\s+(?:just\s+)?(?:fallen|had\s+a\s+(?:bad\s+)?fall|hurt\s+myself|bleeding|choking|"
            r"having\s+(?:a\s+|an\s+)?(?:heart\s+attack|stroke|seizure|chest\s+pains?))\b"
            r"|\bi\s+(?:can't|cannot|can\s+not)\s+(?:breathe|get\s+up|move)\b|\bi\s+fell\s+(?:down|over)\b|\bthis\s+is\s+an\s+emergency\b", "emergency"),
    (r"\b(?:nearest|closest|nearby)\s+(?:\w+\s+)?(?:hospital|clinic|doctor|pharmacy|chemist|shop|store|supermarket|station|stop|atm|bank|restaurant|cafe|hotel|airport|"
     r"petrol\s+pump|police)\b|^\W*where(?:'s|\s+is)\s+(?:the\s+|a\s+)?(?:(?:train|bus|railway|metro|police)\s+station|bus\s+stop|airport)\b", "places"),
    (_ASK + r"(?:play|put\s+on)\s+(?!a\s+(?:game|part|role)\b|with\b)(?:\w+\s+){0,4}(?:music|songs?|videos?|movies?|radio|podcasts?|album|playlist|youtube|spotify)\b", "play"),
    (_ASK + r"(?:(?:call|phone|ring|dial)\s+(?!(?:it|this|that|a|an)\b)\S|(?:text|message|email|whatsapp)\s+(?:my\s+)?\w+\W*(?:$|that\b|to\b|and\b)|"
            r"(?:send|write)\s+(?:\w+\s+){0,3}(?:message|text|email|mail|whatsapp)\b|make\s+a\s+(?:phone\s+)?call\b)", "call"),
    (_ASK + r"(?:open|launch|close|install)\s+(?:the\s+|my\s+|up\s+)?(?:\w+\s+){0,2}(?:youtube|chrome|browser|google|whatsapp|spotify|gmail|instagram|facebook|netflix|"
            r"calculator|notepad|word|excel|settings|apps?|website|program|file|folder)\b", "open"),
    (_ASK + r"(?:what(?:'s|\s+is|\s+will)|how(?:'s|\s+is)|tell\s+me|check|give\s+me|show\s+me)\s+(?:me\s+)?(?:the\s+|today's\s+|tomorrow's\s+)?(?:latest\s+|current\s+)?"
            r"(?:weather|forecast|news|headlines|temperature\s+outside|cricket\s+score|score)(?:\s+(?:be|like|today|tomorrow|tonight|now|right|outside|this|week|in\s+\w+|for\s+\w+))*\W*$"
            r"|^\W*(?:will|is)\s+it\s+(?:going\s+to\s+)?(?:rain|raining|snow|be\s+(?:hot|cold|sunny))\b"
            r"|" + _ASK.lstrip("^") + r"(?:google|search\s+(?:the\s+)?(?:web|internet|online|google)|look\s+(?:it\s+|this\s+|that\s+)?up\s+online)\b", "online"),
    (_ASK + r"(?:(?:turn|switch|put)\s+(?:on|off)\s+(?:the\s+|my\s+|all\s+)?|(?:turn|switch)\s+(?:the\s+|my\s+|all\s+)?(?=(?:\w+\s+){1,3}(?:on|off)\b))"
            r"(?:\w+\s+){0,2}(?:lights?|lamp|fan|tv|television|ac|heater|wi-?fi|bluetooth|laptop|computer|screen|phone|torch|flashlight)\b"
            r"|" + _ASK.lstrip("^") + r"(?:shut\s+down|restart|lock)\s+(?:the\s+|my\s+)?(?:laptop|computer|phone|screen|door)\b", "switch"),
    (_ASK + r"(?:order|buy|book)\s+(?:me\s+)?(?:a|an|the|some|my|\d)\b", "buy"),
    (_ASK + r"(?:take|click|record|save)\s+(?:me\s+)?(?:a\s+|another\s+|this\s+)?(?:photo|picture|selfie|snapshot|video)\b", "photo"),
    (_ASK + r"translate\b|" + _ASK.lstrip("^") + r"(?:say|speak)\b.*\bin\s+(?:hindi|urdu|arabic|kannada|tamil|telugu|malayalam|french|german|spanish)\b", "translate"),
    (r"\bstopwatch\b", "stopwatch"),
]]


def _cannot(text: str) -> str:
    return next((CANNOT[key] for rx, key in _CANNOT if rx.search(text)), "")


def _list_name(text: str) -> str:
    m = re.search(r"\bmy\s+((?:\w+\s+)?list)\b", text, re.I)
    return m[1].lower() if m else "list"


def _list_item(text: str) -> str:
    m = re.search(r"\b(?:add|put|write)\s+(.+?)\s+(?:to|on|onto|in)\s+(?:my|the)\s+((?:\w+\s+)?list)\b", text, re.I)
    return f"on my {m[2].lower()}: {m[1]}"


# Narrow, high-precision rules. Ambiguous inputs fall through to llm_route.
_RULES: list[tuple[re.Pattern[str], str, Callable[[str], str]]] = [
    (_CANNOT[0][0], "cannot", _const(CANNOT["emergency"])),
    (
        re.compile(r"\b(?:stop\s+(?:looking|watching)|(?:turn\s+off|close|switch\s+off)\s+(?:the|your)\s+camera)\b", re.I),
        "stop_looking",
        _const(""),
    ),
    # Pause / resume before stop so "stop listening" routes to pause.
    (
        re.compile(
            r"\b(?:pause|stop)\s+listening\b|\bmute\s+yourself\b|^\W*mute\W*$|\bgo\s+to\s+sleep\b|"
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
    # Timers, alarms and the voice itself. Before notes, because "keep a timer" sounds like something to remember.
    (re.compile(r"^\W*(?:how\s+(?:much|long|many)\b.*\b(?:left|remaining|timer)\b|(?:check|what(?:'s|\s+is))\s+(?:on\s+)?(?:my|the)\s+timer\b)", re.I), "time_left", _const("")),
    (
        re.compile(_ASK + r"(?:cancel|stop|delete|remove|clear|turn\s+off|switch\s+off|end|forget)\s+(?:all\s+)?(?:of\s+)?(?:my\s+|the\s+|that\s+|this\s+|all\s+|every\s+)*"
                   r"(?:\w+[\s-]+){0,2}(?:timer|alarm|reminder)s?\b", re.I),
        "cancel",
        _full,
    ),
    (
        re.compile(_ASK + r"(?:set|start|keep|make|put|begin|create|add|run|give\s+me|have|need|i\s+need|time)\b.*\btimer\b"
                   r"|^\W*(?:\w+\s+)?(?:a\s+)?timer\s+(?:for|of)\b|^\W*(?:a\s+)?\w+[\s-](?:second|minute|hour)s?[\s-]timer\b", re.I),
        "timer",
        _full,
    ),
    (re.compile(_ASK + r"(?:(?:set|make|put|create|add|start)\b.*\balarm\b|wake\s+me\b.*\b(?:at|in|by|tomorrow)\b)|^\W*(?:an\s+)?alarm\s+(?:for|at)\b", re.I), "alarm", _full),
    (
        re.compile(_ASK + r"(?:repeat(?:\s+(?:that|it|yourself|the\s+last\s+(?:thing|answer)))?|say\s+(?:that|it)\s+again|"
                   r"what\s+did\s+you\s+(?:just\s+)?say|come\s+again|pardon(?:\s+me)?)(?:\s+(?:please|again|for\s+me))*\W*$", re.I),
        "repeat",
        _const(""),
    ),
    (
        re.compile(_ASK + r"(?:(?:speak|talk|be|say\s+it|go)\s+)?(?:up|(?:a\s+)?(?:bit|little)?\s*louder|more\s+loudly)(?:\s+please)?\W*$"
                   r"|" + _ASK.lstrip("^") + r"(?:turn|put)\s+(?:(?:it|yourself|(?:the|your)\s+(?:volume|sound|voice))\s+up|up\s+(?:the|your)\s+(?:volume|sound|voice))\b"
                   r"|" + _ASK.lstrip("^") + r"(?:increase|raise)\s+(?:the|your)\s+(?:volume|sound)\b|^\W*volume\s+up\b", re.I),
        "louder",
        _const(""),
    ),
    (
        re.compile(_ASK + r"(?:(?:speak|talk|be|say\s+it|go)\s+)?(?:a\s+)?(?:bit|little)?\s*(?:quieter|softer|more\s+(?:quietly|softly))(?:\s+please)?\W*$"
                   r"|" + _ASK.lstrip("^") + r"(?:turn|put)\s+(?:(?:it|yourself|(?:the|your)\s+(?:volume|sound|voice))\s+down|down\s+(?:the|your)\s+(?:volume|sound|voice))\b"
                   r"|" + _ASK.lstrip("^") + r"(?:decrease|lower|reduce)\s+(?:the|your)\s+(?:volume|sound|voice)\b|^\W*volume\s+down\b", re.I),
        "quieter",
        _const(""),
    ),
    (re.compile(_ASK + r"(?:(?:speak|talk|go|read|say\s+it)\s+)?(?:a\s+)?(?:bit|little)?\s*(?:slower|more\s+slowly|slow\s+down)(?:\s+please)?\W*$", re.I), "slower", _const("")),
    (re.compile(_ASK + r"(?:(?:speak|talk|go|read|say\s+it)\s+)?(?:a\s+)?(?:bit|little)?\s*(?:faster|more\s+quickly|speed\s+up)(?:\s+please)?\W*$", re.I), "faster", _const("")),
    (
        re.compile(r"^\W*(?:how\s+much|what(?:'s|\s+is)|check|tell\s+me|is)\s+(?:me\s+)?(?:my\s+|the\s+|your\s+|our\s+)?(?:laptop(?:'s)?\s+|computer(?:'s)?\s+)?"
                   r"(?:battery|charge|laptop\s+charging)(?:\s+(?:level|percentage|percent|left|at|do\s+(?:i|we|you)\s+have|is\s+left|status|life|now|like|remaining))*\W*$", re.I),
        "battery",
        _const(""),
    ),
    (re.compile(_ASK + r"(?:add|put|write)\s+.+\s+(?:to|on|onto|in)\s+(?:my|the)\s+(?:\w+\s+)?list\b", re.I), "remember", _list_item),
    (
        re.compile(r"^\W*(?:what(?:'s|\s+is|\s+do\s+i\s+have)|read(?:\s+me)?|tell\s+me(?:\s+what(?:'s|\s+is))?|check)\s+(?:on\s+)?my\s+(?:\w+\s+)?list\W*$", re.I),
        "read_list",
        _list_name,
    ),
    (re.compile("|".join(f"(?:{rx.pattern})" for rx, _ in _CANNOT), re.I), "cannot", _cannot),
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
    (re.compile(_ASK + r"(?:delete|remove|erase|clear)\s+(?:that|(?:my\s+|the\s+)?(?:last|latest)\s+note)\W*$", re.I), "forget", _const("that")),
    (re.compile(_ASK + r"(?:delete|remove|erase|clear)\s+all\s+(?:of\s+)?(?:my\s+|the\s+)?notes\W*$", re.I), "forget", _const("everything")),
    (
        re.compile(_ASK + r"(?:delete|remove|erase)\s+(?:my\s+|the\s+)?note\s+(?:about|on|that\s+says)\s+\S", re.I),
        "forget",
        _extract_after(r"note\s+(?:about|on|that\s+says)\s+(.+)$"),
    ),
    (
        re.compile(_ASK + r"(?:(?:take|make|save|write|add)\s+(?:a\s+|down\s+a\s+)?note\b|(?:write|jot)\s+(?:this\s+|that\s+)?down\b)\W*(?:that\s+|saying\s+|to\s+)?\w", re.I),
        "remember",
        _extract_after(r"(?:note|down)\b\W*(?:that\s+|saying\s+|to\s+)?(\w.*)$"),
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


# The model likes to file any instruction under "remember". Only believe it when the user's words say so too.
_MEANS_REMEMBER = re.compile(r"\b(?:remember|memori[sz]e|note|notes|forget|mind|save|store|write|jot|record|know\s+that|keep\s+(?:track|my|this|that|in))\b", re.I)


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
        if action not in _LLM_ACTIONS or (action == "remember" and not _MEANS_REMEMBER.search(text)):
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
