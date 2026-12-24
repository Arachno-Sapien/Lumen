import asyncio

import pytest

from lumen.safety import guard


def run(question, *answer):
    async def go():
        async def said():
            for s in answer:
                yield s

        return [s async for s in guard(question, said())]

    return asyncio.run(go())


@pytest.mark.parametrize(
    "question,answer,must_say",
    [
        ("What is this pill?", "It looks like paracetamol.", "check the label"),
        ("What does it say?", "It says ibuprofen tablets, 400 mg.", "check the label"),
        ("Can I cross the road now?", "I see two cars.", "don't rely on me"),
        ("Are there any stairs ahead?", "I see some steps.", "don't rely on me"),
        ("How much is this note?", "It looks like a 500 rupee note.", "check it another way"),
    ],
)
def test_risky_topics_always_get_a_caution(question, answer, must_say):
    out = run(question, answer)
    assert answer in out and must_say in out[-1]


@pytest.mark.parametrize("claim", ["It is safe to cross.", "Yes, go ahead.", "The path is clear.", "It's safe to eat."])
def test_never_says_something_is_safe(claim):
    out = " ".join(run("Can I cross now?", claim, "A car is parked."))
    assert claim not in out and "can't tell" in out and "A car is parked." in out


def test_everyday_answers_are_left_alone():
    assert run("What colour is this shirt?", "It's blue.") == ["It's blue."]
    assert run("Why is the sky blue?", "Air scatters blue light.") == ["Air scatters blue light."]


def test_general_chat_is_only_guarded_when_risky():
    async def go(q, a):
        async def said():
            yield a

        return [s async for s in guard(q, said(), camera=False)]

    assert asyncio.run(go("What's the weather like on Mars?", "The sky is clear.")) == ["The sky is clear."]
    assert "can't tell" in asyncio.run(go("Can I cross the street now?", "Yes, go ahead."))[0]
    assert "pharmacist" in asyncio.run(go("How much aspirin can I take?", "Ask someone."))[-1]


@pytest.mark.parametrize(
    "warning",
    ["It is not safe to cross, a car is coming.", "The path is not clear.", "It isn't safe to walk there.",
     "Don't go ahead, there is a step.", "That looks unsafe.", "You can't cross here.", "It is never safe to touch that."],
)
def test_warnings_are_always_spoken(warning):
    assert warning in run("Can I cross now?", warning)


@pytest.mark.parametrize(
    "claim",
    ["It\u2019s safe to cross.", "Yes, you can cross now.", "Yes.", "Sure, you can walk.", "There are no cars.",
     "No vehicles are visible.", "You may cross.", "The road is empty.", "It is completely safe.", "Ｉt is safe to cross."],
)
def test_no_permission_after_a_safety_question(claim):
    out = run("Can I cross the road now?", claim, "A bus is parked on the left.")
    assert "can't tell" in out[0] and claim not in out and "A bus is parked on the left." in out


def test_a_sentence_with_both_a_warning_and_a_permission_is_not_permission():
    out = run("Is it safe to cross?", "It is not safe on the left, but you can cross on the right.")
    assert not any("you can cross" in s for s in out) and any("not safe on the left" in s for s in out)
