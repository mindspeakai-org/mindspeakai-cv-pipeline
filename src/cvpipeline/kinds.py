"""Every kind of thing that is followed, and all that is known of it. The only such list.

The detector knows 80 classes and calls them what COCO does ("cell phone"). Those of a home are
reported for the frame they were found in (`scene.HOUSEHOLD`): they are *detectable*. The kinds
here are also followed from frame to frame, with a number: they are *trackable*. What else holds
of a kind is said here, and nowhere else:

- `portable`: a person can pick it up. The rest is furniture;
- `handheld`: small enough that a hand hides part of it, so it is looked for round hands;
- `container`: drinking from it is told of;
- `handled`: reaching for it, picking it up, holding, carrying and putting it down are told of.
  That something can be followed is no reason to tell what people do with it. A hand lies on a
  mouse or a keyboard all day, and nobody has tried those rules on the kinds added in Phase 9D.1;
- `group`: the kinds it is taken for when it is half hidden, or seen from the side;
- `start`: how sure the detector must be of it, on average, to believe it is there. Set per kind,
  because the same score means different things: at 0.45 a mouse was right 7 times in 10 on
  labelled photos and a book 5 times (OBJECT_RECOGNITION.md);
- `largest`: how much of the picture it may fill, corner to corner, before the detector has to be
  surer than that: a phone as big as a window may be one, and no closer look can tell.

A thing the detector has no class for, such as a small pouch, has no kind. It isn't made into the
nearest one.
"""

from dataclasses import dataclass

VESSEL, IN_HAND, FLAT, BAG, CUTLERY = "vessel", "in_hand", "flat", "bag", "cutlery"


@dataclass(frozen=True)
class Kind:
    name: str  # what it is called in ids, actions and history
    label: str  # the detector's class
    title: str  # for people
    group: str | None = None
    start: float = 0.4
    portable: bool = True
    handheld: bool = True
    container: bool = False
    handled: bool = False
    largest: float = 1.0


KINDS = {
    kind.name: kind
    for kind in (
        Kind("bottle", "bottle", "Bottle", VESSEL, container=True, handled=True),
        Kind("cup", "cup", "Cup", VESSEL, container=True, handled=True),
        Kind("glass", "wine glass", "Glass", VESSEL, container=True, handled=True),
        Kind("bowl", "bowl", "Bowl", VESSEL, 0.45),
        Kind("phone", "cell phone", "Mobile phone", IN_HAND, 0.5, handled=True, largest=0.35),
        # A bare fist is often called one, at up to 0.5
        Kind("remote", "remote", "Remote control", IN_HAND, 0.6, handled=True, largest=0.35),
        Kind("mouse", "mouse", "Computer mouse", IN_HAND, largest=0.35),
        Kind("keyboard", "keyboard", "Keyboard", FLAT, 0.45),
        # Anything on a shelf is called one, and so are the lid and the keys of a laptop
        Kind("book", "book", "Book", FLAT, 0.5, handled=True),
        Kind("laptop", "laptop", "Laptop", FLAT, 0.5, handheld=False, handled=True),
        Kind("clock", "clock", "Clock"),
        Kind("backpack", "backpack", "Backpack", BAG, handheld=False, handled=True),
        Kind("handbag", "handbag", "Handbag", BAG, 0.5),
        Kind("suitcase", "suitcase", "Suitcase", BAG, handheld=False),
        Kind("scissors", "scissors", "Scissors", CUTLERY),
        Kind("toothbrush", "toothbrush", "Toothbrush", CUTLERY, 0.45),
        Kind("spoon", "spoon", "Spoon", CUTLERY, 0.5),
        Kind("fork", "fork", "Fork", CUTLERY, 0.45),
        # Part of a sofa or a cushion is called a chair
        Kind("chair", "chair", "Chair", None, 0.55, portable=False, handheld=False),
        Kind("sofa", "couch", "Sofa", None, 0.55, portable=False, handheld=False),
        Kind("table", "dining table", "Table", None, 0.55, portable=False, handheld=False),
        Kind("bed", "bed", "Bed", None, 0.55, portable=False, handheld=False),
    )
}
TRACKED = {kind.label: kind.name for kind in KINDS.values()}  # by the detector's name for it


def _named(quality: str) -> frozenset[str]:
    return frozenset(kind.name for kind in KINDS.values() if getattr(kind, quality))


PORTABLE, HANDHELD = _named("portable"), _named("handheld")
CONTAINERS, HANDLED = _named("container"), _named("handled")


def close(one: str, other: str) -> bool:
    """Whether two kinds are easily taken for one another: they look alike."""
    return one == other or (KINDS[one].group is not None and KINDS[one].group == KINDS[other].group)


def alike(one: str, other: str) -> bool:
    """Whether one may be the other seen badly. A cup behind a fist is called a phone or a remote,
    though they look nothing like it."""
    return close(one, other) or {KINDS[one].group, KINDS[other].group} == {VESSEL, IN_HAND}
