"""What somebody's movement alone looks like: a small forest over `movement`'s numbers.

It was taught with film clips by `evaluation/action_learning.py`, for what body points can show.
Drinking, eating and smoking all bring a hand to the mouth, and from the points alone they can't be
told apart, so they are one kind here, `hand_to_mouth`. Even that is weak evidence: laughing and
talking people put their hands up there too (PHASE_9D.md). So nothing is ever told on its word
alone. `fusion` lets it back up what the pictures say, and the dashboard's details show it.

Activities taught at home use the same numbers with the classifier that the Train page's models
use (`custom`).
"""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .movement import LEARNED, Movement
from .posture_model import Tree

PATH = Path(__file__).parent / "data" / "movement_model.json"
HAND_TO_MOUTH, COMBING, WAVING = "hand_to_mouth", "combing_hair", "waving"
OTHER = "other"


@dataclass(frozen=True)
class MovementModel:
    kinds: tuple[str, ...]  # OTHER among them
    trees: tuple[Tree, ...]

    def shares(self, movement: Movement) -> dict[str, float]:
        """How much of the forest is for each kind; they sum to 1. Not a chance of being right."""
        values = movement.learned.astype(np.float32)  # what scikit-learn compares
        found = np.mean([tree.leaf(values) for tree in self.trees], axis=0)
        return {kind: float(share) for kind, share in zip(self.kinds, found, strict=True)}

    def to_dict(self) -> dict:
        return {
            "features": list(LEARNED),
            "kinds": list(self.kinds),
            "trees": [tree.to_dict() for tree in self.trees],
        }

    @classmethod
    def from_dict(cls, found: dict) -> "MovementModel":
        if found["features"] != list(LEARNED):
            raise ValueError("The movement model was trained on other features")
        return cls(tuple(found["kinds"]), tuple(Tree.from_dict(tree) for tree in found["trees"]))

    @classmethod
    def load(cls, path: Path = PATH) -> "MovementModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


@cache
def shipped() -> MovementModel:
    """The one that comes with the package."""
    return MovementModel.load()
