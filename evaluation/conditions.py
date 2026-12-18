"""Make recorded landmarks harder, to see how recognition copes. Applied to test clips only.

full        as recorded (30 frames a second)
fps15, ...  a camera delivering only that many frames a second
speed1.5    the movement done 1.5 times as fast (0.67 is slower)
mirror      a mirror image: left-handed where the person was right-handed
nohands     no finger detail at all
drop30      the body lost in 30% of frames, at random
"""

import numpy as np

from cvpipeline.features import Track
from cvpipeline.landmarks import ClipLandmarks

# MediaPipe pose points that swap places in a mirror image.
PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 33, 2)]
MIRROR = np.arange(33)
for a, b in PAIRS:
    MIRROR[a], MIRROR[b] = b, a


def apply(condition: str, clip: ClipLandmarks) -> Track:
    track = Track.from_clip(clip)
    if condition == "full":
        return track
    if condition.startswith("fps"):
        rate = float(condition[3:])
        wanted = np.arange(0, track.times[-1] + 1e-9, 1 / rate)
        keep = np.unique(np.clip(np.round(wanted * clip.fps).astype(int), 0, clip.frames - 1))
        return Track(track.times[keep], track.pose[keep], track.hands[keep], track.aspect)
    if condition.startswith("speed"):
        return Track(track.times / float(condition[5:]), track.pose, track.hands, track.aspect)
    if condition == "mirror":
        pose = track.pose[:, MIRROR].copy()
        pose[:, :, 0] = 1 - pose[:, :, 0]
        hands = track.hands[:, ::-1].copy()
        hands[:, :, :, 0] = 1 - hands[:, :, :, 0]
        return Track(track.times, pose, hands, track.aspect)
    if condition == "nohands":
        return Track(track.times, track.pose, np.full_like(track.hands, np.nan), track.aspect)
    if condition.startswith("drop"):
        rng = np.random.default_rng(len(track.times))
        lost = rng.random(len(track.times)) < float(condition[4:]) / 100
        pose, hands = track.pose.copy(), track.hands.copy()
        pose[lost], hands[lost] = np.nan, np.nan
        return Track(track.times, pose, hands, track.aspect)
    raise ValueError(f"Unknown condition {condition}")
