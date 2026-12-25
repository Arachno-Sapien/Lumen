from pathlib import Path

import pytest

from lumen.config import load, save
from lumen.voices import VOICES, choose

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "before",
    [
        '# voice = "old"  # example\nwake_word = false\nvoice_interrupt = true\n',
        'voice = "old"\nwake_word = false\nvoice_interrupt = true\n',
        "wake_word = false\nvoice_interrupt = true\n",
        "",
    ],
)
def test_saving_a_voice_changes_only_the_voice(tmp_path, before):
    path = tmp_path / "config.toml"
    path.write_text(before, encoding="utf-8")
    save(path, "voice", "en_GB-vctk-medium:p254")
    save(path, "voice", "en_GB-vctk-medium:p256")
    cfg = load(path)
    assert cfg.voice == "en_GB-vctk-medium:p256"
    assert path.read_text(encoding="utf-8").count("voice =") == 1
    if before:
        assert (cfg.wake_word, cfg.voice_interrupt) == (False, True)


def test_saving_a_voice_works_on_the_shipped_config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text((ROOT / "config.toml").read_text(encoding="utf-8"), encoding="utf-8")
    save(path, "voice", VOICES[1][1])
    assert load(path).voice == VOICES[1][1]


def pick(tmp_path, *answers):
    path, heard, it = tmp_path / "config.toml", [], iter(answers)

    def ask(_prompt):
        answer = next(it)
        if isinstance(answer, type):
            raise answer
        return answer

    choose(path, ask=ask, say=heard.append)
    return (load(path).voice if path.exists() else None), heard


def test_choose_plays_each_voice_and_keeps_the_last_one_heard(tmp_path):
    first, second = VOICES[0][1], VOICES[1][1]
    assert pick(tmp_path, "1", "99", "nonsense", "2", "") == (second, [first, second])


@pytest.mark.parametrize("answers", [("",), ("2", "q"), ("2", KeyboardInterrupt), (EOFError,)])
def test_leaving_without_keeping_changes_nothing(tmp_path, answers):
    assert pick(tmp_path, *answers)[0] is None
