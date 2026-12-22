import numpy as np
import pytest
from human import skeleton

from cvpipeline.posture import BENDING, LEARNED, LYING, SITTING, STANDING, UNKNOWN, Reading
from cvpipeline.posture_model import NAMES, PostureModel, Tree, features, reading
from cvpipeline.scene import Detection

BOX = (100.0, 50.0, 200.0, 350.0)


def model(unsure=0.6) -> PostureModel:
    """Standing for a tall box, lying for a wide one, and torn for one about square."""
    shape = NAMES.index("box_shape")  # log(width / height)
    tree = Tree(
        left=np.array([1, -1, 3, -1, -1]),
        right=np.array([2, -1, 4, -1, -1]),
        feature=np.array([shape, -2, shape, -2, -2]),
        threshold=np.array([-0.5, -2.0, 0.5, -2.0, -2.0]),
        shares=np.array(
            [[0, 0, 0], [0.0, 0.1, 0.9], [0, 0, 0], [0.4, 0.3, 0.3], [0.9, 0.1, 0.0]], float
        ),
    )
    return PostureModel((LYING, SITTING, STANDING), (tree,), unsure)


def test_features_are_named_and_finite():
    found = features(skeleton(BOX, "standing"), BOX)
    assert found.shape == (len(NAMES),)
    assert np.isfinite(found).all()
    assert found[NAMES.index("box_shape")] == pytest.approx(np.log(100 / 300))
    assert found[NAMES.index("torso_y")] > 0.9  # shoulders above hips: the torso points down


def test_resting_on_a_sofa_is_measured_on_the_lower_half():
    sofa = Detection(57, "couch", (0, 200, 400, 400), 0.9)
    found = features(skeleton(BOX, "sitting"), BOX, [sofa])
    assert found[NAMES.index("on_couch")] == pytest.approx(1.0)
    assert found[NAMES.index("on_bed")] == 0


def test_a_model_survives_being_saved():
    saved = PostureModel.from_dict(model().to_dict())
    values = features(skeleton(BOX, "standing"), BOX)
    assert saved.predict(values) == model().predict(values)


def test_a_model_for_other_features_is_refused():
    found = model().to_dict()
    found["features"] = found["features"][:-1]
    with pytest.raises(ValueError):
        PostureModel.from_dict(found)


def test_the_model_reads_only_what_the_rules_leave_unknown():
    unclear = Reading(UNKNOWN, "legs_hidden")
    tall = reading(model(), skeleton(BOX, "standing"), BOX, [], unclear)
    assert (tall.posture, tall.reason, tall.evidence) == (STANDING, LEARNED, pytest.approx(0.9))
    wide = (100.0, 300.0, 400.0, 380.0)
    assert reading(model(), skeleton(wide, "standing"), wide, [], unclear).posture == LYING
    # Unsure: unknown stays, with the rules' reason
    square = (100.0, 100.0, 200.0, 200.0)
    assert reading(model(), skeleton(square, "standing"), square, [], unclear) is unclear
    # The rules' answers stand, bending included; and without a pose there is nothing to read
    for answer in (Reading(SITTING, None, 0.9), Reading(BENDING, "tilted", 0.8)):
        assert reading(model(), skeleton(BOX, "standing"), BOX, [], answer) is answer
    nothing = Reading(UNKNOWN, "no_pose")
    assert reading(model(), None, BOX, [], nothing) is nothing


def test_the_shipped_model_loads_and_reads_a_pose():
    """Monitoring loads this file for every room: it must be in the package and readable."""
    from cvpipeline import room

    shipped = PostureModel.load(room.POSTURE_MODEL)
    assert set(shipped.classes) <= {LYING, SITTING, STANDING}  # never a class without footage
    assert 0 < shipped.unsure < 1
    chances = shipped.probabilities(features(skeleton(BOX, "standing"), BOX))
    assert chances.sum() == pytest.approx(1.0)
