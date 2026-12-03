"""Record 50 spoken voice commands at 16 kHz mono Int16 for real-mic WER evaluation.

    uv run python scripts/record_testset.py
Reads data/testsets/voice/prompts.txt (one sentence per line) and saves 000.wav..NNN.wav.
"""
from pathlib import Path
import time
import wave

import numpy as np
import sounddevice as sd

ROOT = Path(__file__).resolve().parent.parent
VOICE_DIR = ROOT / "data" / "testsets" / "voice"
PROMPTS_FILE = VOICE_DIR / "prompts.txt"
RATE = 16000
SECONDS = 5

DEFAULT_PROMPTS = [
    "Where did I leave my keys?",
    "Can you find my glasses?",
    "Read the label on this bottle for me.",
    "What does this letter say?",
    "What is in front of me?",
    "What am I holding right now?",
    "Remember that my locker code is 4512.",
    "Don't forget that Ali owes me 2000 rupees.",
    "What time is it?",
    "What is today's date?",
    "Stop talking.",
    "Pause listening.",
    "Resume listening.",
    "Tell me a short joke about cats.",
    "How many days are in a leap year?",
    "Is there a cup on the table?",
    "What colour is this shirt?",
    "Spot my water bottle.",
    "Help me locate my wallet.",
    "Where is the remote?",
    "Read the expiry date on the box.",
    "What is written on this paper?",
    "Transcribe this receipt for me.",
    "Could you read the ingredients list here?",
    "Note that the spare key is under the blue pot.",
    "Keep in mind that I parked on level three.",
    "Remember my doctor appointment is on Friday at ten.",
    "Describe the scene around me.",
    "Does this milk look spoiled?",
    "Are the lights on in this room?",
    "Can you see anyone by the door?",
    "Is the stove burner turned on?",
    "Do you see a mug anywhere?",
    "Look for my phone.",
    "Find the scissors for me.",
    "Where did I put my headphones?",
    "Have you spotted my umbrella?",
    "What does this pill bottle say?",
    "What is printed on this card?",
    "Read this page.",
    "Tell me the time.",
    "What day is it today?",
    "What is the capital of Japan?",
    "Why is the sky blue?",
    "Convert twenty Celsius to Fahrenheit.",
    "Suggest a quick vegetarian dinner idea.",
    "How do I boil a soft egg?",
    "Give me one tip for staying focused while studying.",
    "Remember that Sara is allergic to peanuts.",
    "Please note that the meter reading is 4821.",
]


def save_wav(path: Path, pcm: np.ndarray, rate: int = RATE) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    if not PROMPTS_FILE.exists():
        PROMPTS_FILE.write_text("\n".join(DEFAULT_PROMPTS) + "\n", encoding="utf-8")
        print(f"Wrote {len(DEFAULT_PROMPTS)} starter prompts to {PROMPTS_FILE}")

    prompts = [line.strip() for line in PROMPTS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Recording {len(prompts)} prompts ({SECONDS}s each at {RATE} Hz). Press Ctrl+C to stop.")
    for idx, prompt in enumerate(prompts):
        out = VOICE_DIR / f"{idx:03d}.wav"
        if out.exists():
            print(f"[{idx + 1}/{len(prompts)}] skip existing {out.name}")
            continue
        input(f"\n[{idx + 1}/{len(prompts)}] Press Enter, then say: {prompt!r} ")
        audio = sd.rec(int(SECONDS * RATE), samplerate=RATE, channels=1, dtype="int16")
        sd.wait()
        save_wav(out, audio.reshape(-1))
        print(f"Saved {out.name}")
        time.sleep(0.2)


if __name__ == "__main__":
    main()
