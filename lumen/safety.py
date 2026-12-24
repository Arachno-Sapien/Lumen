"""Safety wording for spoken answers (docs/05). Enforced here because prompts alone get ignored."""

import re
from typing import AsyncIterator

_CLAIMS_SAFE = re.compile(
    r"\b(?:is|are|it's|looks?|seems?|be|perfectly|completely)\s+(?:\w+\s+)?(?:safe|clear)\b(?!\s+(?:sky|glass|bottle|container|that))"
    r"|\bsafe\s+to\b|\bgo\s+ahead\b|\ball\s+clear\b|\bno\s+(?:obstacles|danger|traffic)\b",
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


async def guard(question: str, sentences: AsyncIterator[str], camera: bool = True) -> AsyncIterator[str]:
    """Drop claims that something is safe, and end risky answers with a caution.

    General chat (camera=False) is only guarded on medicine, or when the question itself is risky.
    """
    topics = _TOPICS if camera or any(t.search(question) for t, _ in _TOPICS) else _TOPICS[:1]
    strict = len(topics) == len(_TOPICS)
    said = question
    refused = False
    async for s in sentences:
        said += " " + s
        if strict and _CLAIMS_SAFE.search(s):
            if not refused:
                refused = True
                yield _CANT_TELL
        else:
            yield s
    for topic, caution in topics:
        if topic.search(said):
            yield caution
            return
