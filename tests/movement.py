"""Made-up people making made-up movements, for tests with a known right answer."""

import numpy as np

from cvpipeline.landmarks import ClipLandmarks


def person(
    move="comb",
    seconds=5.0,
    fps=30.0,
    seed=0,
    size=0.2,
    at=(0.5, 0.5),
    speed=1.0,
    aspect=16 / 9,
    stroke=1.0,
    slant=0.0,
    left_handed=False,
):
    """stroke, slant, speed and left_handed are a person's style; size is their distance.

    size is the shoulder width and `at` the mid-shoulder point, as fractions of the height."""
    rng = np.random.default_rng(seed)
    t = np.arange(round(seconds * fps)) / fps
    phase = rng.uniform(0, 2 * np.pi)
    pace = speed * rng.uniform(0.9, 1.1)

    # Offsets from mid-shoulders in shoulder widths. The right hand moves.
    rest = np.tile([-0.6, 1.5], (len(t), 1))
    if move == "comb":  # slow strokes down the side of the head
        wave = np.sin(2 * np.pi * 0.9 * pace * t + phase)
        across, down = 0.1 + slant, 0.35 - slant
        right = np.stack([-0.45 + stroke * across * wave, -0.8 + stroke * down * wave], axis=1)
    elif move == "brush_teeth":  # small fast strokes at the mouth
        wave = np.sin(2 * np.pi * 3.0 * pace * t + phase)
        right = np.stack([-0.2 + 0.12 * wave, -0.4 + 0.02 * wave], axis=1)
    elif move == "wave":  # big sweeps out to the side
        wave = np.sin(2 * np.pi * 1.5 * pace * t + phase)
        right = np.stack([-1.5 + 0.5 * wave, -0.6 + 0.1 * wave], axis=1)
    else:
        right = rest
    right = right + rng.normal(0, 0.04, 2)
    left = np.tile([0.6, 1.5], (len(t), 1)) + rng.normal(0, 0.04, 2)

    body = np.zeros((len(t), 33, 2))
    body[:, 0] = [0, -0.6]
    body[:, 11], body[:, 12] = [0.5, 0], [-0.5, 0]
    body[:, 15], body[:, 16] = left, right
    body[:, 13] = (body[:, 15] + body[:, 11]) / 2 + [0.2, 0.2]
    body[:, 14] = (body[:, 16] + body[:, 12]) / 2 + [-0.2, 0.2]
    body += rng.normal(0, 0.01, body.shape)

    if left_handed:
        body[:, :, 0] *= -1
        body[:, [11, 13, 15, 12, 14, 16]] = body[:, [12, 14, 16, 11, 13, 15]]

    pose = np.full((len(t), 33, 4), 0.99, dtype=np.float32)
    pose[:, :, :2] = (body * size + at) / [aspect, 1]
    hands = np.full((len(t), 2, 21, 3), np.nan, dtype=np.float32)
    return ClipLandmarks(
        fps=fps,
        width=round(720 * aspect),
        height=720,
        pose=pose,
        pose_world=np.zeros((len(t), 33, 3), dtype=np.float32),
        hands=hands,
        people=np.ones(len(t), dtype=np.int16),
    )
