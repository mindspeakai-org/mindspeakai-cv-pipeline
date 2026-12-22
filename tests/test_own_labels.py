"""Reading labels of your own footage for evaluation (evaluation/human.py --split own)."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "evaluation_human", Path(__file__).parents[1] / "evaluation" / "human.py"
)
evaluation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation)

HEADER = "video,start,end,posture,person,room\n"


def clips(tmp_path, rows):
    (tmp_path / "labels.csv").write_text(HEADER + "".join(f"{row}\n" for row in rows))
    return evaluation.own_clips(tmp_path)


def test_spans_become_clips_grouped_by_person(tmp_path):
    found = clips(
        tmp_path,
        [
            "kitchen/a.mp4,0,4.5,standing,Sam,kitchen",
            "kitchen/a.mp4,4.5,9,Bending,Sam,kitchen",
            "bed.mp4,1,30,lying,Alex,bedroom",
        ],
    )
    assert found == [
        ("own/Alex/bed.mp4", "own/bedroom", "bed.mp4", [("lying", 1.0, 30.0)], None),
        (
            "own/Sam/kitchen/a.mp4",
            "own/kitchen",
            "kitchen/a.mp4",
            [("standing", 0.0, 4.5), ("bending", 4.5, 9.0)],
            None,
        ),
    ]
    assert evaluation.group_of(found[1][0]) == "own/Sam"


@pytest.mark.parametrize(
    "rows, problem",
    [
        (["a.mp4,0,4,crouching,Sam,kitchen"], "posture must be one of"),
        (["a.mp4,4,4,sitting,Sam,kitchen"], "start must be before end"),
        (["a.mp4,0,4,sitting,,kitchen"], "name the person"),
        (["a.mp4,0,4,sitting,Sam,kitchen", "a.mp4,4,8,sitting,Alex,kitchen"], "another person"),
        (["a.mp4,0,4,sitting,Sam,kitchen", "a.mp4,3,8,standing,Sam,kitchen"], "overlaps"),
    ],
)
def test_labels_that_cant_be_scored_are_refused_with_the_line(tmp_path, rows, problem):
    with pytest.raises(ValueError, match=problem) as error:
        clips(tmp_path, rows)
    assert f"line {len(rows) + 1}" in str(error.value)
