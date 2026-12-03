import asyncio

from lumen.__main__ import handle


class Deps:
    def __init__(self):
        self.brain_calls = 0

        class B:
            async def reply(_, text, image_b64=None):
                self.brain_calls += 1
                yield "Hi."

        self.brain = B()
        self.client = None
        self.model = "m"


def run(text, deps):
    async def go():
        return [s async for s in handle(text, deps)]

    return asyncio.run(go())


def test_noise_transcript_ignored():
    d = Deps()
    assert run("", d) == [] and run(" a ", d) == [] and d.brain_calls == 0


def test_camera_actions_not_yet():
    assert run("Where did I leave my keys?", Deps()) == ["I can't use the camera yet."]


def test_time_is_answered_locally():
    d = Deps()
    out = run("What time is it?", d)
    assert d.brain_calls == 0 and out and "It's" in out[0]
