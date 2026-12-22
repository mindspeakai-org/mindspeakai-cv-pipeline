"""Made-up skeletons in a person's box, for testing postures without a pose model."""

import numpy as np

from cvpipeline.pose import Pose

NOSE = 0
SHOULDERS, HIPS, KNEES, ANKLES = (11, 12), (23, 24), (25, 26), (27, 28)


def skeleton(box, posture: str, time: float = 0.0, legs: bool = True, knees: bool = True) -> Pose:
    """A pose for someone `posture` in `box`, as fractions of the box placed in frame pixels.

    `legs=False` hides the lower legs (ankles), `knees=False` the knees too.
    """
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if posture == "standing":
        joints = {
            NOSE: (0.5, 0.08),
            SHOULDERS: ((0.35, 0.2), (0.65, 0.2)),
            HIPS: ((0.4, 0.5), (0.6, 0.5)),
            KNEES: ((0.4, 0.74), (0.6, 0.74)),
            ANKLES: ((0.4, 0.97), (0.6, 0.97)),
        }
    elif posture == "sitting":  # seen from the side, thighs level
        joints = {
            NOSE: (0.35, 0.05),
            SHOULDERS: ((0.28, 0.15), (0.32, 0.15)),
            HIPS: ((0.28, 0.55), (0.32, 0.55)),
            KNEES: ((0.68, 0.55), (0.72, 0.57)),
            ANKLES: ((0.68, 0.95), (0.72, 0.97)),
        }
    elif posture == "sitting_facing":  # facing the camera: thighs foreshortened
        joints = {
            NOSE: (0.5, 0.05),
            SHOULDERS: ((0.3, 0.15), (0.7, 0.15)),
            HIPS: ((0.38, 0.5), (0.62, 0.5)),
            KNEES: ((0.36, 0.65), (0.64, 0.65)),
            ANKLES: ((0.36, 0.9), (0.64, 0.9)),
        }
    elif posture == "knees_up":  # on a sofa with the knees drawn up
        joints = {
            NOSE: (0.4, 0.05),
            SHOULDERS: ((0.3, 0.15), (0.34, 0.15)),
            HIPS: ((0.3, 0.75), (0.34, 0.75)),
            KNEES: ((0.6, 0.4), (0.64, 0.42)),
            ANKLES: ((0.75, 0.72), (0.8, 0.74)),
        }
    elif posture == "bending":  # from the side, reaching down: torso level, legs straight
        joints = {
            NOSE: (0.05, 0.55),
            SHOULDERS: ((0.15, 0.4), (0.18, 0.42)),
            HIPS: ((0.62, 0.3), (0.65, 0.32)),
            KNEES: ((0.62, 0.64), (0.66, 0.65)),
            ANKLES: ((0.6, 0.97), (0.66, 0.97)),
        }
    elif posture == "bending_slightly":  # torso about 55 degrees from vertical
        joints = {
            NOSE: (0.05, 0.25),
            SHOULDERS: ((0.12, 0.3), (0.15, 0.31)),
            HIPS: ((0.5, 0.45), (0.53, 0.46)),
            KNEES: ((0.5, 0.72), (0.53, 0.72)),
            ANKLES: ((0.5, 0.97), (0.53, 0.97)),
        }
    elif posture == "sitting_forward":  # at a table, leaning over it
        joints = {
            NOSE: (0.75, 0.15),
            SHOULDERS: ((0.6, 0.2), (0.63, 0.21)),
            HIPS: ((0.3, 0.55), (0.33, 0.56)),
            KNEES: ((0.7, 0.55), (0.73, 0.57)),
            ANKLES: ((0.7, 0.95), (0.73, 0.97)),
        }
    elif posture == "lying":
        joints = {
            NOSE: (0.05, 0.4),
            SHOULDERS: ((0.18, 0.35), (0.18, 0.6)),
            HIPS: ((0.5, 0.4), (0.5, 0.62)),
            KNEES: ((0.72, 0.42), (0.72, 0.6)),
            ANKLES: ((0.95, 0.42), (0.95, 0.6)),
        }
    else:
        raise ValueError(posture)
    points = np.zeros((33, 3))
    for index, place in joints.items():
        indices = (index,) if isinstance(index, int) else index
        places = (place,) if isinstance(index, int) else place
        for i, (fx, fy) in zip(indices, places, strict=True):
            visible = (legs or i not in ANKLES) and (knees or i not in KNEES)
            points[i] = (x1 + fx * width, y1 + fy * height, 0.95 if visible else 0.1)
    return Pose(points, time)
