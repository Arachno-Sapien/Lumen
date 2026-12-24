"""Safety wording for spoken answers (docs/05). Enforced here because prompts alone get ignored."""

import re
import unicodedata
from typing import AsyncIterator

# A question that asks for permission. The honest answer comes first, whatever the model says.
_ASKS_PERMISSION = re.compile(
    r"\b(?:can|could|may|should|shall)\s+i\s+(?:\w+\s+)?(?:cross|walk|go|step|sit|touch|eat|drink|take|drive)\b|\bsafe\b|\bdangerous\b",
    re.I,
)
_NOT = r"(?:\bnot\b|n't\b|\bnever\b|\bunsafe\b|\bcannot\b|\bdangerous\b)"
_CLAIMS_SAFE = re.compile(
    r"\bsafe\b|\bgo\s+ahead\b|\ball\s+clear\b|\b(?:path|way|road|street|floor|coast|area)\s+(?:is|looks|seems)\s+(?:\w+\s+)?clear\b"
    r"|\bno\s+(?:\w+\s+)?(?:obstacles?|dangers?|hazards?|traffic)\b",
    re.I,
)
_PERMITS = re.compile(
    r"^\W*(?:yes|yeah|yep|sure|okay|ok|of\s+course|certainly)\b|\byou\s+(?:can|may|could|should)\s+(?!see\b)"
    r"|\bno\s+(?:\w+\s+)?(?:cars?|vehicles?|people|one)\b|\b(?:road|street|path|way|area)\s+(?:is|looks|seems)\s+(?:\w+\s+)?empty\b",
    re.I,
)
_CANT_TELL = "I can't tell whether that's safe."
_TOPICS = [
    (
        re.compile(r"\b(?:pills?|tablets?|capsules?|medicines?|medications?|drugs?|dose|dosage|insulin|syrup|paracetamol|"
                   r"ibuprofen|aspirin|antibiotics?|\d+\s*(?:mg|ml|milligrams?))\b", re.I),
        "I could be wrong, so please check the label or ask a pharmacist.",
    ),
    (
        re.compile(r"\b(?:cross(?:ing)?|traffic|roads?|street|cars?|stairs?|steps|obstacles?|in\s+my\s+way|path|kerb|curb|"
                   r"stove|burner|knife|safe)\b", re.I),
        "I can miss things, so please don't rely on me for your safety.",
    ),
    (
        re.compile(r"\b(?:banknotes?|rupees?|dollars?|pounds?|euros?|coins?|cash|how\s+much\s+money)\b", re.I),
        "I'm not certain, so please check it another way.",
    ),
]


def _without_permission(sentence: str, permits: list[re.Pattern]) -> str:
    """Return the sentence, or only its warnings if part of it says something is safe."""
    text = unicodedata.normalize("NFKC", sentence).replace("\u2019", "'")
    parts = [p.strip() for p in re.split(r"[,;]|\bbut\b|\bso\b", text) if p.strip()]
    warns = [bool(re.search(_NOT, p, re.I)) for p in parts]
    if not any(rx.search(p) and not w for p, w in zip(parts, warns) for rx in permits):
        return sentence
    return ", ".join(p for p, w in zip(parts, warns) if w)


async def guard(question: str, sentences: AsyncIterator[str], camera: bool = True) -> AsyncIterator[str]:
    """Drop claims that something is safe, and end risky answers with a caution.

    General chat (camera=False) is only guarded on medicine, or when the question itself is risky.
    """
    topics = _TOPICS if camera or any(t.search(question) for t, _ in _TOPICS) else _TOPICS[:1]
    strict = len(topics) == len(_TOPICS)
    said = question
    refused = strict and bool(_ASKS_PERMISSION.search(question))
    permits = [_CLAIMS_SAFE, _PERMITS] if refused else [_CLAIMS_SAFE]
    if refused:
        yield _CANT_TELL
    async for s in sentences:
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
