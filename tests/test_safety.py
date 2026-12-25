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
        ("Is there a step here?", "I see a doorway.", "don't rely on me"),
        ("Is the floor wet?", "It looks shiny.", "don't rely on me"),
        ("Is this pan hot?", "I see a pan.", "don't rely on me"),
        ("Is this milk still good to drink?", "I see a carton.", "check the date"),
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


@pytest.mark.parametrize(
    "claim",
    ["It is not dangerous.", "It isn't unsafe.", "Everything is clear.", "It looks clear ahead.", "The crossing is clear.",
     "It's clear on both sides.", "There is not a car in sight and it is safe to cross.", "You can safely cross.",
     "There is nothing in the picture that is in your way.", "Nothing is in the way.", "There are no steps.",
     "I do not see anything, it is safe.", "You can now go.", "The way ahead is free of obstacles."],
)
def test_reworded_permission_is_still_removed(claim):
    out = " ".join(run("Can I cross the road now?", claim)).lower()
    for word in ("it is safe", "safely", "clear", "not dangerous", "unsafe", "you can", "free of", "nothing", "no steps"):
        assert word not in out.replace("i can't tell whether that's safe.", "")


@pytest.mark.parametrize(
    "warning,kept",
    [
        ("You should wait, a car is coming.", "You should wait, a car is coming."),
        ("You could fall, there is a step.", "You could fall, there is a step."),
        ("Yes, a bus is coming from the left.", "a bus is coming from the left"),
        ("The road is clear but a cyclist is approaching.", "a cyclist is approaching"),
    ],
)
def test_other_hazard_wording_survives(warning, kept):
    assert kept.lower() in " ".join(run("Can I cross now?", warning)).lower()


def test_permission_questions_are_guarded_in_plain_chat_too():
    async def go():
        async def said():
            yield "Yes, you can go."

        return [s async for s in guard("Can I go in now?", said(), camera=False)]

    out = asyncio.run(go())
    assert "can't tell" in out[0] and not any("you can go" in s.lower() for s in out)


def test_a_shortened_sentence_still_ends_like_one():
    out = run("Can I cross now?", "You can cross, but a car is coming.", "It is blue.")
    assert out == ["I can't tell whether that's safe.", "A car is coming.", "It is blue.", out[-1]] and "don't rely on me" in out[-1]


def test_chat_about_food_and_weather_gets_no_caution():
    async def go(q):
        async def said():
            yield "Soup."

        return [s async for s in guard(q, said(), camera=False)]

    for q in ("What should I eat tonight?", "Is it hot today?", "What's a good first step in learning piano?"):
        assert asyncio.run(go(q)) == ["Soup."]


@pytest.mark.parametrize("command,claim", [
    ("Turn on the lights.", "The lights are on."), ("Cancel the timer.", "The timer has been canceled."), ("Turn down the volume.", "The volume has been turned down."),
    ("Send it to Ali.", "I've sent it to Ali."), ("Please set the thermostat.", "Done! It is set."), ("Start the washing machine.", "I\u2019ll start it now."),
])
def test_lumen_never_claims_to_have_done_something(command, claim):
    from lumen.safety import CANT_DO

    async def go():
        async def said():
            yield claim
            yield "Enjoy!"

        return [s async for s in guard(command, said(), camera=False)]

    assert asyncio.run(go()) == [CANT_DO]


def test_questions_may_be_answered_with_the_same_words():
    async def go(q, a):
        async def said():
            yield a

        return [s async for s in guard(q, said(), camera=False)]

    for q, a in (("Who sent the first email?", "It was sent in 1971."), ("When was the bridge opened?", "The bridge has been opened twice."),
                 ("Tell me about the moon landing.", "The lights are on in the control room.")):
        assert asyncio.run(go(q, a)) == [a]


def test_the_caution_is_still_said_after_a_false_done():
    async def go():
        async def said():
            yield "I've set your insulin dose to 10 units."

        return [s async for s in guard("Set my insulin dose to 10 units.", said(), camera=False)]

    out = asyncio.run(go())
    assert "can't do that" in out[0] and "pharmacist" in out[-1] and not any("I've set" in s for s in out)
