"""Safety wording for spoken answers (docs/05). Enforced here because prompts alone get ignored."""

import re
import unicodedata
from typing import AsyncIterator

_ACTION = r"(?:cross|walk|go|step|sit|touch|eat|drink|take|drive|proceed|continue|pass|start|move|enter|leave)"
# A question that asks for permission. The honest answer comes first, whatever the model says.
# "What should I eat?" asks for ideas, so it isn't one, but "What should I take?" may be about medicine.
_ASKS_PERMISSION = re.compile(
    rf"(?!\bshould\s+i\s+(?:eat|drink)\b)\b(?:can|could|may|should|shall)\s+i\s+(?:\w+\s+)?{_ACTION}\b"
    r"|(?<!what )\bshould\s+i\s+(?:eat|drink)\b|\bsafe\b|\bdangerous\b", re.I)
# Used instead of such a question, so the model is never asked to judge safety.
HAZARDS = (
    "In two short sentences, say what is in this picture and where: first the nearest large things and anything on the "
    "ground, then anything that moves. Only describe what you see. Do not say whether it is safe or what to do."
)
_CLAIMS_SAFE = re.compile(
    r"\bsafe(?:ly)?\b|\b(?:is|are|it's|looks?|seems?|be|perfectly|completely|all)\s+(?:(?!not\b|never\b)\w+\s+)?clear\b"
    r"(?!\s+(?:sky|glass|bottle|container|that|plastic|liquid|water))|\bgo\s+ahead\b"
    r"|\b(?:not|n't|isn't|aren't|nothing)\s+(?:\w+\s+)?(?:dangerous|unsafe|risky|hazardous|a\s+(?:problem|danger|risk))\b"
    r"|\b(?:no|without|free\s+of)\s+(?:\w+\s+)?(?:obstacles?|dangers?|hazards?|risks?|traffic|stairs?|steps?)\b"
    r"|\bnothing\s+(?:\w+\s+){0,7}?in\s+(?:your|the)\s+way\b",
    re.I,
)
_PERMITS = re.compile(
    r"^\W*(?:yes|yeah|yep|sure|okay|ok|of\s+course|certainly)\b"
    rf"|\byou\s+(?:can|may|could|should)\s+(?:\w+ly\s+|just\s+|now\s+)?{_ACTION}\b"
    r"|\bno\s+(?:\w+\s+)?(?:cars?|vehicles?|people|one)\b|\b(?:road|street|path|way|area)\s+(?:is|looks|seems)\s+(?:\w+\s+)?empty\b",
    re.I,
)
# "not safe", "isn't very safe", "never safe": the negation has to belong to the match itself.
_NEGATED = re.compile(r"(?:\bnot|n't|\bnever|\bcannot|\bno\s+longer)\s+(?:\w+\s+){0,2}$", re.I)
_CLAUSE = re.compile(r"[,;:.!?]+\s*|\s+(?:but|so|and|because|since|as|while|although|though)\s+", re.I)
_CANT_TELL = "I can't tell whether that's safe."
_TOPICS = [
    (
        re.compile(r"\b(?:pills?|tablets?|capsules?|medicines?|medications?|drugs?|dose|dosage|insulin|syrup|paracetamol|"
                   r"ibuprofen|aspirin|antibiotics?|\d+\s*(?:mg|ml|milligrams?))\b", re.I),
        "I could be wrong, so please check the label or ask a pharmacist.",
    ),
    (
        re.compile(r"\b(?:cross(?:ing)?|traffic|roads?|street|cars?|stairs?|steps|obstacles?|in\s+my\s+way|path|kerb|curb|"
                   r"stove|burner|knife|safe|a\s+step|(?:is|are)\s+(?:this|that|these|the)\s+(?:\w+\s+)?(?:hot|wet|slippery|sharp|live))\b", re.I),
        "I can miss things, so please don't rely on me for your safety.",
    ),
    (
        re.compile(r"\b(?:banknotes?|rupees?|dollars?|pounds?|euros?|coins?|cash|how\s+much\s+money)\b", re.I),
        "I'm not certain, so please check it another way.",
    ),
    (
        re.compile(r"\b(?:expired?|expiry|use\s+by|mou?ld\w*|allerg\w+|gone\s+off|still\s+(?:\w+\s+)?(?:good|fresh))\b", re.I),
        "I can't judge food from a picture, so please check the date and the ingredients.",
    ),
]


_COMMAND = re.compile(
    r"^\W*(?:(?:please|can\s+you|could\s+you|will\s+you|and|now|okay|ok|hey)\W+)*(?:set|turn|switch|start|stop|cancel|send|add|delete|remove|open|close|"
    r"play|pause|change|keep|put|make|schedule|book|call|text|save|lock|unlock|mute|order|buy|pay|print|share|post|record|take|speak|"
    r"note|remember|increase|decrease|raise|lower|clear|email|message|download|install|update|restart|shut|connect|charge)\b", re.I)
_CLAIMS_DONE = re.compile(
    r"\b(?:has|have|is|are)\s+(?:now\s+|been\s+|being\s+)+(?:set|turned|cancell?ed|sent|added|deleted|removed|opened|closed|started|stopped|saved|"
    r"scheduled|playing|played|changed|booked|ordered|muted|locked|unlocked|increased|decreased|raised|lowered|on|off|open|updated|recorded)\b"
    r"|\bI(?:'ve|\s+have|'ll|\s+will|'m|\s+am)\s+(?:now\s+|just\s+)*(?:set|turn|cancel|send|sent|add|delet|remov|open|clos|start|stop|sav|schedul|"
    r"play|chang|book|order|mut|lock|unlock|increas|decreas|rais|lower|call|text|messag|record|remind|remember|keep|not(?:e|ing)\b)\w*\b"
    r"|\b(?:lights?|volume|music|timer|alarm|fan|tv|screen|camera|door)\s+(?:is|are)\s+(?:now\s+)?(?:on|off|up|down|open|closed|set|playing|running)\b"
    r"|^\W*(?:done|all\s+set)\b", re.I)
CANT_DO = "I can't do that. I can answer questions, look with the camera, keep notes, and set timers and reminders."


def pretends(command: str, sentence: str) -> bool:
    """True if the model says it carried out a command. It can't: it only writes text (docs/09, Finding 10)."""
    return bool(_COMMAND.search(command) and _CLAIMS_DONE.search(sentence.replace("\u2019", "'")))


def asks_permission(question: str) -> bool:
    return bool(_ASKS_PERMISSION.search(question))


def _without_permission(sentence: str, permits: list[re.Pattern]) -> str:
    """Return the sentence without the clauses that say something is safe. Warnings always stay."""
    text = unicodedata.normalize("NFKC", sentence).replace("\u2019", "'")

    def permits_something(clause: str) -> bool:
        return any(not _NEGATED.search(clause[: m.start()]) for rx in permits for m in rx.finditer(clause))

    clauses = [c.strip() for c in _CLAUSE.split(text) if c and c.strip()]
    kept = [c for c in clauses if not permits_something(c)]
    if len(kept) == len(clauses):
        return sentence
    text = re.sub(r"^(?:but|and|so)\s+", "", ", ".join(kept), flags=re.I)
    return text[:1].upper() + text[1:] + "." if text else ""


async def guard(question: str, sentences: AsyncIterator[str], camera: bool = True) -> AsyncIterator[str]:
    """Drop claims that something is safe, and end risky answers with a caution.

    General chat (camera=False) is only guarded on medicine, or when the question itself is risky.
    """
    refused = asks_permission(question)
    strict = camera or refused or any(t.search(question) for t, _ in _TOPICS)
    topics = _TOPICS if strict else _TOPICS[:1]
    said = question
    permits = [_CLAIMS_SAFE, _PERMITS] if refused else [_CLAIMS_SAFE]
    if refused:
        yield _CANT_TELL
    async for s in sentences:
        if not camera and pretends(question, s):
            yield CANT_DO
            break  # the caution below still has to be said
        said += " " + s
        kept = _without_permission(s, permits) if strict else s
        if kept != s and not refused:
            refused = True
            yield _CANT_TELL
        if kept:
            yield kept
    for topic, caution in topics:
        if topic.search(said):
            yield caution
            return
