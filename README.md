# pipeline

Turns a recorded clip into pose and hand landmarks, and checks whether the take is usable.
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
