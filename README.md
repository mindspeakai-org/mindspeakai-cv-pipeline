# pipeline

Turns recorded clips into pose and hand landmarks, checks whether each take is usable, and trains
a model that recognises the activity in recordings or live video.
Has no knowledge of the API or database.

Needs [uv](https://docs.astral.sh/uv/) and `ffmpeg`.

## Use

```sh
uv sync
uv run cvpipeline clip.webm out/     # writes out/video.mp4 and out/landmarks.npz
uv run pytest
```

The first run downloads two MediaPipe models to `~/.cache/cvpipeline/models`
(change with `CVPIPELINE_MODELS`). After that nothing leaves the machine.

## What it produces

| Array | Shape | Notes |
|---|---|---|
| `pose` | frames, 33, 4 | x, y as a fraction of the image, z, visibility |
| `pose_world` | frames, 33, 3 | metres, centred on the hips |
| `hands` | frames, 2, 21, 3 | `[left, right]`, the person's own left and right |
| `people` | frames | distinct people seen |

NaN means "not detected". Video is converted to a constant 30 fps, so frame `i` is at `i / 30`
seconds. Recordings must not be mirrored, or left and right hands swap.

## Quality checks

A take is flagged if it is under 1 second, the person or both shoulders aren't visible for 90% of
it, the active wrist is in view for under 60%, or a second person appears in over 10% of frames.
Missing finger detail is reported but never fails a take: hands go behind the head when combing.

## Recognising activities

1. `features.py` describes each 2 seconds of movement relative to the body: where the hands are,
   how far and fast they move, and their rhythm. Distance, position and frame rate don't matter.
2. `activity.py` trains a small classifier on those features, with three ways to say "unsure":
   low confidence, movement unlike anything recorded, and windows that disagree.
3. `live.py` announces an activity only when about a second of predictions agree.

`train()` needs at least 5 usable clips each of one activity and one other thing to compare it to.
It measures itself on sessions held out of training, and picks the confidence cutoff that keeps
false alarms on background clips to 5% or less.

### How well does it work?

Checked on 185 usable clips from HMDB51 (film and web video), training and testing on different
source videos. This is much harder than the demo: strangers, odd angles, low resolution.

| Trained on | Activity clips recognised | Background clips misreported |
|---|---|---|
| Hair brushing | 10 of 42 | 2 of 120 |
| Hair brushing and drinking | 11 of 65 (no drinking) | 5 of 120 |

So it stays quiet when it doesn't know, but does not generalise to strangers from this little
data. Expect to record the people you want to recognise. Camera position matters: 57% of hair
brushing clips filmed from the front were usable, 22% from behind, 14% of close-ups.
