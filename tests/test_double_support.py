"""Double support measured from foot immobility, on a synthetic side-view walk."""
import numpy as np
import pytest

from myogait.analysis import _spatiotemporal

FPS, STRIDE = 60.0, 1.1
# These feet start and stop instantly: differentiation blurs it by 1.5 frames.
TOLERANCE = 1.5 / FPS


def _walk(ds, camera=0.0, event_delay=0, feet=True):
    """Feet still during stance, moving in swing; ds = one double support (s)."""
    stance = STRIDE / 2 + ds
    t = np.arange(0, 6.6, 1 / FPS)
    x, events = {}, {}
    for side, start in (("left", 0.0), ("right", STRIDE / 2)):
        c = (t - start) / STRIDE
        k, u = np.floor(c), (c % 1.0) * STRIDE
        s = np.clip((u - stance) / (STRIDE - stance), 0, 1)
        x[side] = 0.1 * (k + s + start / STRIDE) + camera * t
        hs = [start + i * STRIDE for i in range(6)]
        events[f"{side}_hs"] = [{"frame": int(round(h * FPS)) + event_delay} for h in hs]
        events[f"{side}_to"] = [{"frame": int(round((h + stance) * FPS)) + event_delay}
                                for h in hs]
    frames = []
    for i in range(len(t)):
        lm = {}
        for side in ("left", "right") if feet else ():
            lm[f"{side.upper()}_HEEL"] = {"x": float(x[side][i]), "y": 0.9}
            lm[f"{side.upper()}_FOOT_INDEX"] = {"x": float(x[side][i]) + 0.03, "y": 0.9}
        frames.append({"frame_idx": 100 + i, "landmarks": lm})
    cycles = []
    for v in events.values():
        for e in v:
            e["frame"] += 100
    for side in ("left", "right"):
        hs = [e["frame"] for e in events[f"{side}_hs"]]
        cycles += [{"side": side, "start_frame": a, "end_frame": b, "duration": STRIDE,
                    "stance_pct": 60.0} for a, b in zip(hs[1:], hs[2:])]
    return frames, cycles, events


@pytest.mark.parametrize("ds", [0.08, 0.12, 0.20])
@pytest.mark.parametrize("camera", [0.0, 0.08])
def test_measures_the_duration_even_with_a_moving_camera(ds, camera):
    frames, cycles, events = _walk(ds, camera)
    st = _spatiotemporal(cycles, events, FPS, frames)
    assert st["double_support_method"] == "foot_immobility"
    assert st["double_support_left_s"] == pytest.approx(ds, abs=TOLERANCE)
    assert st["double_support_right_s"] == pytest.approx(ds, abs=TOLERANCE)
    assert st["double_support_pct"] == pytest.approx(200 * ds / STRIDE, abs=200 * TOLERANCE / STRIDE)


def test_event_delay_has_no_effect():
    values = [_spatiotemporal(c, e, FPS, f)["double_support_pct"]
              for f, c, e in (_walk(0.12, event_delay=d) for d in (0, -2))]
    assert values[0] == values[1]


def test_falls_back_to_events_without_feet():
    frames, cycles, events = _walk(0.12, feet=False)
    for given in (frames, None):
        st = _spatiotemporal(cycles, events, FPS, given)
        assert st["double_support_method"] == "events"
        assert st["double_support_pct"] == st["double_support_events_pct"] == 20.0
        assert st["double_support_left_s"] is None
