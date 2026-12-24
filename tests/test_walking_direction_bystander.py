"""A bystander tracked before and after the walk must not decide its direction."""
import numpy as np
import pytest

from myogait.axis_utils import detect_walking_direction_from_feet

FPS = 60


def _frame(i, hip, toe, swing):
    return {"frame_idx": i, "landmarks": {
        "LEFT_HEEL": {"x": hip + swing, "y": 0.9},
        "LEFT_FOOT_INDEX": {"x": hip + swing + toe, "y": 0.9},
        "RIGHT_HEEL": {"x": hip - swing, "y": 0.9},
        "RIGHT_FOOT_INDEX": {"x": hip - swing + toe, "y": 0.9},
        "LEFT_ANKLE": {"x": hip + swing, "y": 0.88},
        "RIGHT_ANKLE": {"x": hip - swing, "y": 0.88}}}


def _clip(sign, static=150, walk=120, speed=0.007):
    frames = []
    for i in range(2 * static + walk):
        k = i - static
        if 0 <= k < walk:
            frames.append(_frame(i, 0.5 + sign * speed * (k - walk / 2), sign * 0.03,
                                 0.07 * np.sin(2 * np.pi * k / FPS)))
        else:  # someone standing, feet pointing the other way
            frames.append(_frame(i, 0.2, -sign * 0.02, 0.01))
    return {"meta": {"fps": FPS}, "frames": frames}


@pytest.mark.parametrize("sign,expected", [(1, "right"), (-1, "left")])
def test_static_bystander_is_ignored(sign, expected):
    assert detect_walking_direction_from_feet(_clip(sign)) == expected


@pytest.mark.parametrize("sign,expected", [(1, "right"), (-1, "left")])
def test_treadmill(sign, expected):
    assert detect_walking_direction_from_feet(
        _clip(sign, static=0, walk=300, speed=0)) == expected


def test_static_clip_still_answers():
    clip = {"meta": {"fps": FPS}, "frames": [_frame(i, 0.5, 0.03, 0.0) for i in range(100)]}
    assert detect_walking_direction_from_feet(clip) == "right"


def test_no_feet_returns_default():
    clip = {"frames": [{"landmarks": {}}, {"landmarks": None}]}
    assert detect_walking_direction_from_feet(clip, default="unknown") == "unknown"


@pytest.mark.parametrize("stance,flagged", [(40.0, True), (61.0, False)])
def test_swapped_events_are_reported(stance, flagged):
    from myogait.pipeline import _diagnose
    cycles = {"cycles": [{"side": s, "stance_pct": stance} for s in ("left", "right")] * 3}
    warnings = _diagnose({"frames": []}, cycles, cycles)["warnings"]
    assert any("probably swapped" in w for w in warnings) is flagged
