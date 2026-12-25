# Results, 24 and 25 December 2026

Reference laptop, AC power, Ollama 0.40.21, `qwen3-vl:2b-instruct-q4_K_M`. Speech is synthetic (Piper, `en_US-lessac-medium`) except in the realvoice section. What the numbers mean is explained in [docs/09, section 7](../09-research-foundation.md#7-results-so-far).

- `2026-12-24-rehearsal-run1.jsonl` and `run2`: one line per turn, written by the app. The first 27 turns are single commands and the last 6 are three interruptions. In run 2, "Stop talking." correctly produced no audio, so it logs `null`. Run 1 used an earlier copy of the script with the same method.
- Before the pre-roll fix, the same rehearsal logged 18 of 33 turns. That log wasn't kept.

- `2026-12-24-rehearsal-run4.jsonl`: the same rehearsal with Phases 2 to 6 built, using a stock photo in place of the webcam. First audio 1,595 / 2,670 ms, higher because camera questions now get real answers. Interruption to silence 466, 493 and 467 ms, 33 of 33 turns logged.
- `2026-12-25-rehearsal-run5.jsonl`: the same rehearsal after the Phase 7 changes. First audio 1,236 / 1,987 ms over all 27 commands, interruption to silence 442, 454 and 455 ms, 33 of 33 turns logged. "Stop talking." again correctly made no sound. `frame_ms` is new: the time to get one picture, here from a file.
- `2026-12-25-live-session.jsonl`: six live turns with a real voice. The first four used the laptop's microphone and webcam, the last two an Android phone over Tailscale.
- `2026-12-25-rehearsal-run6.jsonl`: the same rehearsal after the dashboard was added, with 1.3 GB of graphics memory used by other programs. First audio 1,420 / 2,335 ms, interruption to silence 377, 388 and 373 ms, 33 of 33 turns logged.
- `2026-12-25-rehearsal-run7.jsonl`: the same rehearsal with timers, "hey Lumen" and the new answers. Medians: rules 636 ms, chat 1,395 ms, look and read 2,008 ms.
- `2026-12-25-dashboard-session.jsonl`: five live turns on the laptop, started from the desktop icon.
- `2026-12-25-phone-session.jsonl`: eight live turns on an Android phone over Tailscale.
- `2026-12-25-all-live-turns.jsonl`: every live turn up to 25 December 2026, 14:33, timings only. It contains the separate live sessions listed here. The first 17 rows leave out about 183 ms of speaker delay, and the 7 rows from 12:39 to 12:40 on 25 December are from when Ollama was stopped. `look` and `find_object` rows from 24 December only said that the feature wasn't available yet.
- `2026-12-24-live-session.jsonl`: 23 live turns with a real voice after the echo fix. In the first 17, `first_audio_ms` leaves out about 183 ms of speaker delay. The last 6 were recorded after the speaker fix and include it.
- `2026-12-24-echo-loop.jsonl`: the live session where Lumen answered its own voice (docs/09, Finding 5). Don't use its timings as normal latency.

The output below is from the second run of each experiment. Each can be repeated with `uv run python scripts/experiments.py <name>`.

## preroll

```
noise_rms=8 lead_ms=0 empty=0/50 wer=0.044
noise_rms=8 lead_ms=160 empty=0/50 wer=0.069
noise_rms=8 lead_ms=320 empty=0/50 wer=0.045
noise_rms=8 lead_ms=512 empty=0/50 wer=0.036
noise_rms=8 lead_ms=768 empty=0/50 wer=0.038
noise_rms=8 lead_ms=1024 empty=6/50 wer=0.157
noise_rms=8 lead_ms=1344 empty=21/50 wer=0.448
noise_rms=80 lead_ms=0 empty=0/50 wer=0.047
noise_rms=80 lead_ms=160 empty=0/50 wer=0.057
noise_rms=80 lead_ms=320 empty=0/50 wer=0.049
noise_rms=80 lead_ms=512 empty=1/50 wer=0.056
noise_rms=80 lead_ms=768 empty=5/50 wer=0.145
noise_rms=80 lead_ms=1024 empty=21/50 wer=0.452
noise_rms=80 lead_ms=1344 empty=48/50 wer=0.964
```

First run, empty results only, for leads of 0, 160, 320, 512, 768, 1,024 and 1,344 ms: very quiet room 0, 0, 0, 0, 0, 5, 27. Light noise 0, 0, 0, 0, 7, 20, 44.

## bargein

```
frames=3 detected=50/50 ms={'n': 50, 'p50': 160, 'p95': 320} within_300ms=47
frames=4 detected=50/50 ms={'n': 50, 'p50': 192, 'p95': 352} within_300ms=42
frames=5 detected=50/50 ms={'n': 50, 'p50': 224, 'p95': 384} within_300ms=39
frames=6 detected=50/50 ms={'n': 50, 'p50': 256, 'p95': 416} within_300ms=37
frames=7 detected=50/50 ms={'n': 50, 'p50': 288, 'p95': 544} within_300ms=28
```

First run, p50 for 3 to 7 frames: 160, 192, 224, 288 and 320 ms.

## gpuidle

```
idle_s=0 router_ms={'n': 10, 'p50': 170.3, 'p95': 177.2} gpu_before=not recorded
idle_s=1 router_ms={'n': 10, 'p50': 165.7, 'p95': 200.6} gpu_before=1890 MHz, P0
idle_s=3 router_ms={'n': 10, 'p50': 349.8, 'p95': 360.3} gpu_before=397 MHz, P3
```

First run, p50: 172, 163 and 363 ms for gaps of 0, 1 and 3 s.

## rehearse

Independently timed, not from the app's log:

| | Run 1 | Run 2 |
|---|---|---|
| First audio p50 / p95 | 600 / 1,616 ms | 604.5 / 1,592.8 ms |
| Interruption to silence | 414, 417, 410 ms | 454, 436, 457 ms |
| Turns logged | 33 of 33 | 33 of 33 |

Run 3, after the echo fix and with `voice_interrupt` on: first audio 595 / 1,659 ms, interruption to silence 483, 468 and 467 ms, 33 of 33 turns logged. The log is `2026-12-24-rehearsal-run3.jsonl`.

## realvoice

50 prompts read once by one speaker (the author) into the laptop microphone. The recordings themselves are personal, so they stay in `data/testsets/voice/`, which isn't in git. Only clips with a wrong word or a wrong action are listed.

```
Where did I leave my keys? -> Where did I leave my teeth? | want find_object, got find_object
Read the label on this bottle for me. -> Read the table on this bottle for me | want read_text, got read_text
Remember that my locker code is 4512. -> Remember that my local code is 4512. | want remember, got remember
Don't forget that Ali owes me 2000 rupees. -> Dope forget that Ali owes me two thousand copies. | want remember, got remember
Pause listening. -> Bars, listenin'. | want pause, got look
Spot my water bottle. -> Sport my water-butter it. | want find_object, got look
Transcribe this receipt for me. -> Transcribed is visible for me. | want read_text, got read_text
Note that the spare key is under the blue pot. -> Note that the spare key is under the blue part. | want remember, got remember
Remember my doctor appointment is on Friday at ten. -> Remember my doctor's appointment is on Friday at 10. | want remember, got remember
Does this milk look spoiled? -> Does this milk look spoil? | want look, got look
Are the lights on in this room? -> Are the light on in this room? | want look, got look
Is the stove burner turned on? -> Is the stuff burner on? | want look, got look
Do you see a mug anywhere? -> Do you see a mug anywhere? | want find_object, got look
Read this page. -> Read the speech. | want read_text, got read_text
Suggest a quick vegetarian dinner idea. -> Suggested a quick vegetarian dinner idea. | want chat, got chat
wer_norm=0.095 (95% 0.041 to 0.159) action_right=47/50
```

`python -m lumen.bench voice-real`, two runs on the same recordings:

| | Moonshine base | Whisper base |
|---|---|---|
| WER raw / spellings folded | 11.0% / 9.5% | 10.2% / 9.0% |
| Time p50 | 129 and 109 ms | 1,077 and 1,008 ms |
| Time p95 | 438 and 186 ms | 1,434 and 1,065 ms |

Scaling each clip to a fixed peak (0.1, 0.3, 0.5 or 0.9 of full scale) before Moonshine gave a WER of 9.8, 10.6, 8.6 and 8.4%, against 9.5% unscaled. That's a change of a few words over 50 clips, so no gain step was added.

## wakeecho

One run, 24 December 2026, after the echo fix.

```
echo_vs_voice=0.0 heard=20/20 false_before=0 ms_after_phrase={'n': 20, 'p50': -6.1, 'p95': 60.2}
echo_vs_voice=0.25 heard=19/20 false_before=0 ms_after_phrase={'n': 19, 'p50': 50.0, 'p95': 192.4}
echo_vs_voice=0.5 heard=12/20 false_before=0 ms_after_phrase={'n': 12, 'p50': 223.8, 'p95': 341.9}
echo_vs_voice=0.75 heard=4/20 false_before=0 ms_after_phrase={'n': 4, 'p50': 174.2, 'p95': 213.0}
echo_vs_voice=1.0 heard=2/20 false_before=0 ms_after_phrase={'n': 2, 'p50': 121.6, 'p95': 121.6}
echo_vs_voice=1.5 heard=1/20 false_before=0 ms_after_phrase={'n': 1, 'p50': 124.3, 'p95': 124.3}
```

## teach_simulation

`uv run python scripts/teach_simulation.py`, final code:

```
insulin pen   found 4/10 false 2/10
wallet        found 6/10 false 1/10
keys          found 6/10 false 0/10
medicine box  found 8/10 false 0/10
glasses case  found 5/10 false 0/10
TOTAL found 29 /50, false alarms 3 /50
```

The planned crop grid, on the same kind of scenes: 21 of 50 found, 2 of 50 false alarms.
