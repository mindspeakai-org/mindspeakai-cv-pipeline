"""Describe a few seconds of movement as a fixed list of numbers.

Everything is measured relative to the body, so distance from the camera, position in the room
and frame rate don't matter. Nothing here sees pixels: no face, clothes or background.
"""

from dataclasses import dataclass

import numpy as np

from .landmarks import ELBOWS, NOSE, SHOULDERS, WRISTS, ClipLandmarks

RATE = 15  # samples per second; live video and recordings are both resampled to this
WINDOW = 2.0  # seconds of movement behind each prediction
STEP = 0.5  # seconds between windows
MIN_WINDOW = 1.5  # shorter clips give one window, if they are at least this long
MAX_GAP = 0.4  # bridge detection gaps up to this long
MIN_BODY = 0.7  # share of a window in which the body must be found
VISIBLE = 0.5
MIN_MOVEMENT = 0.03  # shoulder widths; anything smaller is detector jitter, with no real rhythm

# What windows() returns: every statistic for the first signal, then for the second, and so on.
SIGNALS = ["head_x", "head_y"] + [
    f"{side}_{part}"
    for side in ("left", "right")
    for part in (
        *("wrist_x", "wrist_y"),  # from the nose
        *("elbow_x", "elbow_y"),  # from mid-shoulders
        *("forearm_x", "forearm_y"),  # wrist from elbow
        *("spread", "pinch"),  # fingers
    )
]
STATISTICS = ["seen", "mean", "deviation", "low", "high", "speed", "frequency", "rhythm"]

FINGERTIPS = [4, 8, 12, 16, 20]
PALM = 9  # base of the middle finger


@dataclass
class Track:
    """A stretch of landmarks with the time of each frame, in seconds."""

    times: np.ndarray  # (frames,)
    pose: np.ndarray  # (frames, 33, 4)
    hands: np.ndarray  # (frames, 2, 21, 3)
    aspect: float  # image width / height

    @classmethod
    def from_clip(cls, clip: ClipLandmarks) -> "Track":
        times = np.arange(clip.frames) / clip.fps
        return cls(times, clip.pose, clip.hands, clip.width / clip.height)


def windows(track: Track) -> np.ndarray:
    """Features for each usable window in a track: (windows, features)."""
    signals = _signals(track)
    if signals is None:
        return np.empty((0, 0))
    size, step = round(WINDOW * RATE), round(STEP * RATE)
    total = len(signals)
    if total < size:
        starts = [0] if total >= round(MIN_WINDOW * RATE) else []
    else:
        starts = range(0, total - size + 1, step)
    found = [_describe(signals[start : start + size]) for start in starts]
    found = [features for features in found if features is not None]
    return np.array(found) if found else np.empty((0, 0))


def statistic(features: np.ndarray, name: str, signals: list[str] = SIGNALS) -> np.ndarray:
    """Pick one statistic for some signals out of windows(): (windows, signals)."""
    table = features.reshape(len(features), len(SIGNALS), len(STATISTICS))
    return table[:, [SIGNALS.index(signal) for signal in signals], STATISTICS.index(name)]


def clip_windows(clip: ClipLandmarks) -> np.ndarray:
    return windows(Track.from_clip(clip))


def latest(track: Track) -> np.ndarray | None:
    """Features for the last WINDOW seconds, or None if the body wasn't visible enough."""
    recent = track.times > track.times[-1] - WINDOW
    cut = Track(track.times[recent], track.pose[recent], track.hands[recent], track.aspect)
    signals = _signals(cut)
    if signals is None or len(signals) < round(MIN_WINDOW * RATE):
        return None
    return _describe(signals)


def _signals(track: Track) -> np.ndarray | None:
    """Body-relative measurements over time, evenly sampled: (samples, signals)."""
    if len(track.times) < 2:
        return None
    stretch = np.array([track.aspect, 1.0])  # so that x and y are in the same unit
    body = track.pose[:, :, :2] * stretch
    hands = track.hands[:, :, :, :2] * stretch
    seen = track.pose[:, :, 3] >= VISIBLE  # False where the pose is missing (NaN)

    shoulders = np.where(seen[:, SHOULDERS].all(axis=1)[:, None, None], body[:, SHOULDERS], np.nan)
    centre = shoulders.mean(axis=1)
    widths = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1)
    if np.isnan(widths).all():
        return None
    unit = max(float(np.nanmedian(widths)), 1e-3)  # one shoulder width

    nose = np.where(seen[:, NOSE, None], body[:, NOSE], np.nan)
    columns = [(nose - centre) / unit]
    for side in (0, 1):
        wrist = np.where(seen[:, WRISTS[side], None], body[:, WRISTS[side]], np.nan)
        elbow = np.where(seen[:, ELBOWS[side], None], body[:, ELBOWS[side]], np.nan)
        hand = hands[:, side]
        palm = np.linalg.norm(hand[:, PALM] - hand[:, 0], axis=1)
        palm = np.where(palm > 1e-4, palm, np.nan)
        spread = np.linalg.norm(hand[:, FINGERTIPS] - hand[:, [0]], axis=2).mean(axis=1) / palm
        pinch = np.linalg.norm(hand[:, 4] - hand[:, 8], axis=1) / palm
        columns += [
            (wrist - nose) / unit,
            (elbow - centre) / unit,
            (wrist - elbow) / unit,
            spread[:, None],
            pinch[:, None],
        ]
    return _resample(track.times, np.concatenate(columns, axis=1))


def _resample(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Sample evenly at RATE. Short gaps are bridged, long ones stay NaN."""
    count = int(np.floor((times[-1] - times[0]) * RATE + 1e-6)) + 1
    grid = times[0] + np.arange(count) / RATE
    result = np.full((count, values.shape[1]), np.nan)
    for column in range(values.shape[1]):
        known = ~np.isnan(values[:, column])
        if not known.any():
            continue
        at, value = times[known], values[known, column]
        after = np.clip(np.searchsorted(at, grid), 0, len(at) - 1)
        before = np.clip(np.searchsorted(at, grid, side="right") - 1, 0, len(at) - 1)
        outside = np.maximum(np.maximum(at[0] - grid, grid - at[-1]), 0)
        gap = np.maximum(at[after] - at[before], outside)
        filled = np.interp(grid, at, value)
        result[:, column] = np.where(gap <= MAX_GAP, filled, np.nan)
    return result


def _describe(signals: np.ndarray) -> np.ndarray | None:
    """Summarise each signal: where it sits, how far and fast it moves, and its rhythm."""
    known = ~np.isnan(signals)
    if known[:, 0].mean() < MIN_BODY:
        return None
    features = []
    for column, present in zip(signals.T, known.T, strict=True):
        share = present.mean()
        if share < 0.3:
            # Mostly unseen: say so, rather than describe a few stray points.
            features.append([0.0] * len(STATISTICS))
            continue
        index = np.arange(len(column))
        filled = np.interp(index, index[present], column[present])
        speed = np.abs(np.diff(filled)) * RATE
        frequency, strength = _rhythm(filled)
        low, high = np.percentile(filled, [5, 95])
        features.append(
            [share, filled.mean(), filled.std(), low, high, speed.mean(), frequency, strength]
        )
    return np.array(features).ravel()


def _rhythm(signal: np.ndarray) -> tuple[float, float]:
    """The main frequency in Hz, and how much of the movement it explains (0 to 1)."""
    index = np.arange(len(signal))
    flat = signal - np.polyval(np.polyfit(index, signal, 1), index)
    if flat.std() < MIN_MOVEMENT:
        return 0.0, 0.0
    power = np.abs(np.fft.rfft(flat * np.hanning(len(flat)))) ** 2
    power[0] = 0
    peak = int(power.argmax())
    around = power[max(peak - 1, 1) : peak + 2].sum()
    return peak * RATE / len(signal), float(around / power.sum())
