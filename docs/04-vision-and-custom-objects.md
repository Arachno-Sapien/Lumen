# 04 Vision and custom objects

Status, 25 December 2026: tiers 1 to 3, spatial words, guide mode and teach mode stage A are built and pass automated tests with stock and drawn images. Scene questions have been used live with a webcam and a phone (12 questions), and finding once. Guide mode and teaching haven't been tried with a real camera, accuracy hasn't been measured, and stage B isn't built. Where the code differs from the design below, a "What was built" note says so. The theory behind these choices is in [docs/09](09-research-foundation.md).

## Three tiers, cheapest first

| Tier | What | Model | Device | Cost per call | Used for |
|---|---|---|---|---|---|
| Detect | Boxes for 80 common object classes | RF-DETR Nano | Intel iGPU via OpenVINO | 76 ms at 384 px (measured, FP32) | people, chairs, cups, bottles, phones, laptops, cars |
| Recognize | "Is this box my object?" | DINOv2 ViT-S/14 embeddings + stored vectors | Intel iGPU via OpenVINO | 291 ms for a batch of 16 crops (measured) | taught objects: keys, wallet, glasses, medicine, a specific mug |
| Understand | Free-form questions, reading, describing | Qwen3-VL 2B | NVIDIA GPU via Ollama | about 850 ms to first token for a fresh image (measured) | "what's in front of me", reading labels, anything else |

The brain only reaches tier 3 when tiers 1 and 2 can't answer. "Where is the cup?" is a tier 1 question. "Where are my keys?" is tier 2. "Is the stove on?" goes to tier 3.

COCO (the dataset behind most small detectors) includes cup, bottle, cell phone, book, scissors, remote, laptop, chair, couch, bed, dining table, toilet, tv, person, car, bus, bicycle, dog, cat and about 60 more. It does not include keys, wallets, glasses, pills, doors or stairs. Don't promise those through tier 1.

## Spatial descriptions

A box is useless to someone who can't see the screen. `find.py` turns each box into words with a few lines of arithmetic. No model is needed.

Horizontal position comes from the box centre `cx` as a fraction of frame width, converted to a real angle using the camera's horizontal field of view `HFOV`:

```
angle = atan((2*cx - 1) * tan(HFOV / 2))     # degrees, negative is left
hour  = 12 + angle / 30                      # each clock hour is 30 degrees
```

An earlier version of this doc mapped the frame edges straight to 9 and 3 o'clock. That's wrong: it assumes the camera sees 180 degrees. A camera with a 70 degree field of view only reaches 35 degrees to each side, which is about 11 to 1 o'clock. The old rule would have sent a user reaching for something at 35 degrees out to 90 degrees.

A camera that faces the user, like a laptop webcam, is mirrored from the user's side: the left of its picture is their right. For such a camera (`camera_faces_user = true`) Lumen swaps the sides and doesn't use clock directions at all.

One camera frame therefore only spans two or three clock positions. For finer detail, use words such as "slightly right", or have the user turn until the object is at 12 o'clock.

Distance comes from box area as a fraction of frame area. This is only a rough cue, because a large object far away fills the same area as a small one nearby. When the object's real size is known (a taught object, or a class with a typical size), a pinhole estimate is better: `distance = focal_length_px * real_height / box_height_px`.

| Measure | Rule | Words |
|---|---|---|
| Direction (clock style) | `hour` above, rounded. With a 70 degree camera: 11, 12 or 1. | "at 1 o'clock" |
| Direction (word style) | the same angle: under 6 degrees "straight ahead", under 14 "slightly to your left", else "on your left" | "on your left" |
| Height | `cy < 0.33` "high up", `> 0.67` "low down" | "low down" |
| Distance | area over 25%: "very close, within reach"; 5 to 25%: "close"; under 5%: "further away" | "close" |
| Anchor | nearest other detected box, if any | "next to the cup" |

The dashboard also shows the last picture with the found object outlined.

Example output: "Your keys are at 1 o'clock, close, next to the laptop."

The field of view differs between a laptop webcam and a phone's main camera, and between portrait and landscape. `camera_fov` can be changed on the Settings page. The distance thresholds are fixed in the code and still have to be tested with real users. These rules are pure functions, so they're the first thing to unit test.

## Using the VLM well

Prompt templates live in `vision.py`, and the system prompt in `brain.py`. A few rules make a 2B VLM much more reliable:

- Ask one specific question per image. "Read the expiry date on this box" works better than "tell me about this".
- Tell it to say when it's unsure. For example, the system prompt includes: "If you cannot see something clearly, say so. Never guess medicine names, amounts of money, or whether something is safe."
- For reading, ask for the text verbatim first and an interpretation second.
- Qwen3-VL can return bounding boxes for named objects (grounding), as JSON like `[{"bbox_2d": [x1, y1, x2, y2], "label": "umbrella"}]` with coordinates on a 0 to 1000 scale relative to the image (pixel = value / 1000 x width or height). Use this as the open-vocabulary fallback in `find_object` ("where is the red umbrella?") when the name is neither a COCO class nor a taught object. Grounding accuracy on the 2B model is lower than on bigger ones, so results are presented as "I think...". What was built adds a second look: asked for keys, the model pointed at a remote, so it now also has to agree about a close crop. That got 11 of 13 test searches right, with no false finds.
- Send 640 px frames. Ollama resizes images itself, so a fresh image costs about 780 ms of prefill at any size (docs/03).

## Teach mode, stage A: no training

This is how Lumen learns "my keys" in about 5 seconds, with no GPU training and nothing sent anywhere.

### Flow

1. User: "Hey Lumen, this is my insulin pen." The router picks `teach`. The dashboard's Memory page has a button for the same thing.
2. Lumen: "Hold it in front of the camera and turn it slowly." The hub asks the client for frames at 4 fps for 5 seconds, which gives about 20 frames.
3. For each frame, crop the object:
   - If the detector found a box near the frame centre, use it (padded 2%).
   - Otherwise use a centre crop of 50% of the frame. People naturally hold things up in the middle.
4. Drop blurry crops. The variance of the Laplacian (`cv2.Laplacian(gray, cv2.CV_64F).var()`) below a threshold means motion blur. This takes a millisecond per crop.
5. Embed each remaining crop with DINOv2 at 224 px. L2-normalize it and store it as float16 (384 values, 768 bytes) in the `objects` table.
6. Lumen: "Got it. I'll recognise your insulin pen now." If fewer than 8 good crops survived, ask the user to try again in better light.

By default the crops are not saved, only the vectors. A vector holds far less than the photo, but it isn't anonymous: published work has reconstructed recognisable approximations of images from deep features ([docs/10](10-references.md), refs 29 and 30). So the vectors get the same protection as the rest of the memory database. Letting users keep crops for stage B is planned.

### What was built instead of the crop grid

The grid below was tried first and worked badly. In a simulation with five drawn objects and 100 cluttered scenes (`scripts/teach_simulation.py`), it found 21 of 50, because a small object fills little of a large crop. The code now uses the detector's own outlines, up to 32, including ones it can't name. They covered the object in 48 of 50 scenes. The score is the mean of the three closest stored views, and it has to beat the background and every other taught object.

Result: 29 to 31 of 50 found, 3 of 50 false alarms. That misses the 80% target, so recognition is the weak step, not location. Lumen says "I think" for taught objects. The thresholds (0.4 and 0.03) were tuned on drawings and have to be retuned on real objects. A search takes about 1 s, against the 400 ms target.

### Finding a taught object (original design)

`find_object(name)` with a taught name:

1. Get a frame. Run the detector at a low confidence threshold (0.2), so it proposes many boxes of any class.
2. Add a fixed grid of extra crops (3x3 plus a 2x2 overlapping grid, 13 crops). Small objects such as keys often get no detector box.
3. Keep at most 16 candidates (detector boxes first, then grid crops) and embed them in one batch. Measured: 291 ms for 16 crops on the iGPU, 1,054 ms on the CPU.
4. Compute cosine similarity against all stored vectors for that object with one NumPy matrix multiply, and take the best score per crop.
5. Report a match if the best score is above the object's threshold and clearly above the best score against a stored "background" set (crops of empty table, floor and wall taken during setup). The margin test cuts false positives.
6. On a match, the box becomes spatial words. With no match: "I don't see your insulin pen. Try moving the camera slowly around the room." Guide mode can then keep looking at 1 to 2 fps.

Thresholds: start at a cosine similarity of 0.6 and a margin of 0.1, then tune them on your own test set (docs/06). They will differ between objects and cameras. That's expected, and it's why they are stored per object.

### Why no vector database

A user with 50 taught objects at 20 vectors each has 1,000 vectors of 384 numbers each. As a float16 NumPy array, that's 768 KB, and a search is one matrix multiply that takes well under a millisecond. A vector database would add a dependency, a process or file format, and RAM, to make something that already takes microseconds slower. Revisit this past about 100,000 vectors, which a personal assistant will never reach.

### A faster option to try later

DINOv2 also gives one embedding per 14x14 patch of the image. Comparing the stored object vector against every patch of one full-frame pass gives a similarity heatmap. Its peak is the object's location, so you replace 13 grid crops with one forward pass. It's less accurate for small objects. Try it only if the grid method is too slow in measurements.

## Teach mode, stage B: real fine-tuning (optional)

Stage A recognizes one specific item well. It's weaker at categories with lots of variation, such as all banknotes of a currency, all pill types in a box, or product types on a shelf. For those, fine-tune the detector.

### Pipeline (offline, in `scripts/train_detector.py`)

1. Collect images. Use teach-mode captures where the user opted in, plus extra photos. Aim for about 50 to 150 images per class from varied angles, light and backgrounds.
2. Auto-label. Run an open-vocabulary detector (Grounding DINO) or the Qwen3-VL grounding prompt over each image to propose boxes, then refine them with SAM 2 tiny if masks help. This runs once, offline, so heavy models are fine.
3. Review. A small page served by the hub shows each proposed box with accept, fix and reject buttons. Never train on unreviewed auto-labels.
4. Train RF-DETR Nano (Apache 2.0) or YOLO26n (AGPL-3.0) on the reviewed set. On the 4 GB GPU: quit Ollama first, use 416 to 512 px input, batch size 4 to 8, mixed precision and about 50 to 100 epochs. Run it overnight.
5. Export to ONNX, convert to OpenVINO IR, quantize to INT8 with NNCF, and run the test set again before and after quantization.
6. Swap the model file in `data/models/` and restart the hub.

### What's worth fine-tuning

| Use case | Why stage A isn't enough |
|---|---|
| Local currency notes | Many denominations, both sides, worn and folded notes. Mistakes here cost money. |
| Medicine packs for one household | Similar boxes, small text, high stakes. Pair it with VLM reading of the label for a second check. |
| Kitchen items for cooking help | Many categories, cluttered scenes |

## Reading text

Only the first step is built: the VLM reads everything. RapidOCR and the receipt flow are planned.

Reading goes through the VLM first, because it handles signs, labels and short text in any layout well. For full pages, long receipts or anything the user wants copied exactly, run RapidOCR on the CPU. It's faster than a 1024 px VLM prefill, keeps the GPU free and gives the text in reading order. Then hand the text to the LLM to summarize or answer questions about it.

Receipt flow: RapidOCR, then the LLM in JSON mode with a fixed schema (`merchant`, `date` as ISO 8601, `items[]`, `total`, `currency`), then validate the fields with Pydantic. Reject the result and ask again if the total doesn't match the sum of the items within rounding.

## Safety rules for vision answers

These go in the system prompt and in the tool code. Docs/05 has the full list.

- Never say something is safe ("safe to cross", "safe to eat", "no obstacles"). Describe what is seen and how sure the model is.
- Medicine: "This looks like your insulin pen. Please check the label before using it." Always name the uncertainty.
- Money: read the note and also report the confidence. If the detector and VLM disagree, say so.
- If the image is too dark or blurry (Laplacian variance and mean brightness checks run before the VLM), say that instead of guessing.
