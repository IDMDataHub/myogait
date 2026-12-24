"""Coronal-view parameters on a synthetic walker seen by a pinhole camera."""

import copy

import numpy as np
import pytest

import myogait as mg

FPS, W, H, FOCAL, CAM_H = 60.0, 1920, 1080, 1650.0, 1.2
STRIDE, SPEED, STANCE, STATURE = 1.1, 1.2, 0.62, 1.70


def _foot(t, phase):
    """Forward position, ankle height and foot pitch of one foot."""
    c = t / STRIDE + phase
    n, u = np.floor(c), c % 1.0
    length = SPEED * STRIDE
    s = np.clip((u - STANCE) / (1 - STANCE), 0, 1)
    y = (n - phase + 0.31 + (s - np.sin(2 * np.pi * s) / (2 * np.pi))) * length
    lift = 0.10 * np.sin(np.pi * s) ** 2
    pitch = (-0.6 * np.exp(-((u - STANCE) / 0.07) ** 2)
             + 0.35 * np.exp(-(((u + 0.5) % 1.0 - 0.5) / 0.05) ** 2))
    return y, lift, pitch


def make_walk(view="front", width_l=0.10, width_r=0.10, obliquity=5.0,
              lean=3.0, seconds=6.0, mirrored=False):
    t = np.arange(0, seconds, 1 / FPS)
    body = SPEED * t
    pts = {}
    w = 2 * np.pi * t / STRIDE
    ob, ln = np.radians(obliquity) * np.sin(w), np.radians(lean) * np.sin(w)
    for side, sx, phase, half in (("LEFT", -1, 0.0, width_l / 2),
                                  ("RIGHT", 1, 0.5, width_r / 2)):
        y, lift, pitch = _foot(t, phase)
        x = np.full_like(t, sx * half)
        pts[f"{side}_ANKLE"] = (x, y, 0.08 + lift)
        pts[f"{side}_HEEL"] = (x, y - 0.05, 0.03 + lift - 0.05 * np.sin(pitch))
        pts[f"{side}_FOOT_INDEX"] = (x, y + 0.15, 0.03 + lift + 0.15 * np.sin(pitch))
        pts[f"{side}_HIP"] = (sx * 0.09 * np.cos(ob), body, 0.9 - sx * 0.09 * np.sin(ob))
        top = 0.08 + 0.722 * STATURE - 0.9
        pts[f"{side}_SHOULDER"] = (sx * 0.18 + top * np.sin(ln), body,
                                   0.9 + top * np.cos(ln))
    end = body[-1] + 3.0
    frames = [{"frame_idx": i, "landmarks": {}} for i in range(len(t))]
    for name, (x, y, z) in pts.items():
        depth = end - y if view == "front" else y + 3.0
        flip = -1 if view == "front" else 1
        u = (W / 2 + flip * FOCAL * x / depth) / W
        v = (H / 2 - FOCAL * (z - CAM_H) / depth) / H
        if mirrored:
            u = 1 - u
            name = (name.replace("LEFT", "RIGHT") if "LEFT" in name
                    else name.replace("RIGHT", "LEFT"))
        for i in range(len(t)):
            frames[i]["landmarks"][name] = {"x": float(u[i]), "y": float(v[i])}
    return {"meta": {"fps": FPS, "width": W, "height": H},
            "extraction": {"was_flipped": mirrored}, "frames": frames}


@pytest.mark.parametrize("view", ["front", "back"])
def test_recovers_known_gait(view):
    r = mg.analyze_coronal(make_walk(view), height_m=STATURE)
    assert r["view"] == view
    assert r["step_width"]["mean_cm"] == pytest.approx(10, abs=1.0)
    assert r["step_width"]["ground_plane_scale"]
    assert r["double_support"]["stride_time_s"] == pytest.approx(STRIDE, abs=0.03)
    assert r["pelvic_obliquity"]["rom_deg"] == pytest.approx(10, abs=1.5)
    assert r["trunk_sway"]["lean_rom_deg"] == pytest.approx(6, abs=1.0)


@pytest.mark.parametrize("view", ["front", "back"])
def test_signs_are_anatomical(view):
    data = make_walk(view)
    s = mg.analyze_coronal(data, height_m=STATURE)["series"]
    expected = np.sin(2 * np.pi * np.array(s["time_s"]) / STRIDE)
    assert np.corrcoef(s["pelvic_obliquity_deg"], expected)[0, 1] > 0.95  # left hip up
    assert np.corrcoef(s["trunk_lean_deg"], expected)[0, 1] > 0.95  # to the right


@pytest.mark.parametrize("view", ["front", "back"])
def test_mirrored_extraction_gives_identical_sides(view):
    a = mg.analyze_coronal(make_walk(view), height_m=STATURE)
    b = mg.analyze_coronal(make_walk(view, mirrored=True), height_m=STATURE)
    assert a["events"]["left_hs"] == b["events"]["left_hs"]
    np.testing.assert_allclose(a["series"]["pelvic_obliquity_deg"],
                               b["series"]["pelvic_obliquity_deg"], atol=1e-6)


def test_without_height_lengths_are_relative():
    r = mg.analyze_coronal(make_walk())
    assert not r["calibrated"] and "mean_cm" not in r["step_width"]
    assert r["step_width"]["mean_pct_height"] == pytest.approx(100 * 0.10 / STATURE, abs=0.7)


def test_crossing_feet_give_negative_width():
    r = mg.analyze_coronal(make_walk(width_l=-0.04, width_r=-0.04), height_m=STATURE)
    assert r["step_width"]["mean_cm"] < 0


def test_manual_events_drive_double_support():
    ev = {"left_hs": [{"time": 1.0}, {"time": 2.1}], "right_hs": [{"time": 1.55}, {"time": 2.65}],
          "right_to": [{"time": 1.2}, {"time": 2.3}], "left_to": [{"frame": 105}]}
    r = mg.analyze_coronal(make_walk(), height_m=STATURE, events=ev)
    assert r["events"]["method"] == "user"
    assert r["double_support"]["mean_s"] == pytest.approx(0.2, abs=0.001)


def test_turn_at_the_end_is_ignored():
    data = make_walk(seconds=7.0)
    for f in data["frames"][330:]:
        for j in ("SHOULDER", "HIP"):
            lm = f["landmarks"]
            lm[f"LEFT_{j}"], lm[f"RIGHT_{j}"] = lm[f"RIGHT_{j}"], lm[f"LEFT_{j}"]
    r = mg.analyze_coronal(data, height_m=STATURE)
    assert r["series"]["time_s"][-1] < 5.7


def test_detect_events_format_and_input_untouched():
    data = make_walk()
    before = copy.deepcopy(data)
    mg.analyze_coronal(data, height_m=STATURE)
    assert data == before
    ev = mg.detect_coronal_events(data)["events"]
    assert {"left_hs", "left_to", "right_hs", "right_to", "fps"} <= set(ev)
    assert all({"frame", "time", "confidence"} <= set(e) for e in ev["left_hs"])


def test_side_view_is_flagged():
    data = make_walk()
    assert mg.is_coronal_view(data)
    for f in data["frames"]:
        for j in ("SHOULDER", "HIP"):
            f["landmarks"][f"LEFT_{j}"]["x"] = f["landmarks"][f"RIGHT_{j}"]["x"] + 0.001
    assert not mg.is_coronal_view(data)


def test_unusable_tracking_raises():
    with pytest.raises(ValueError):
        mg.analyze_coronal({"frames": []})
    data = make_walk()
    for f in data["frames"]:
        f["landmarks"].pop("LEFT_ANKLE")
    with pytest.raises(ValueError, match="tracked together"):
        mg.analyze_coronal(data)


def test_implausible_motion_is_flagged():
    r = mg.analyze_coronal(make_walk(lean=25.0), height_m=STATURE)
    assert any("Implausible" in w for w in r["warnings"])
    assert not mg.analyze_coronal(make_walk(), height_m=STATURE)["warnings"][1:]


def test_there_and_back_pools_both_passes():
    away, back = make_walk("back"), make_walk("front")
    offset = len(away["frames"]) + 60  # one second to turn, not tracked
    for f in back["frames"]:
        f["frame_idx"] += offset
    both = {**away, "frames": away["frames"] + back["frames"]}
    r = mg.analyze_coronal(both, height_m=STATURE)
    single = [mg.analyze_coronal(make_walk(v), height_m=STATURE) for v in ("back", "front")]
    assert r["view"] == "both"
    assert [p["view"] for p in r["passes"]] == ["back", "front"]
    assert r["step_width"]["n"] == sum(s["step_width"]["n"] for s in single)
    assert r["step_width"]["mean_cm"] == pytest.approx(10, abs=1.0)
    # no stride may span the turn
    assert r["double_support"]["stride_time_s"] == pytest.approx(STRIDE, abs=0.03)
    expected = np.sin(2 * np.pi * (np.array(r["series"]["time_s"]) % (offset / FPS)) / STRIDE)
    assert np.corrcoef(r["series"]["trunk_lean_deg"], expected)[0, 1] > 0.95


def test_automatic_double_support_from_the_back_is_flagged():
    def flagged(view, **kw):
        r = mg.analyze_coronal(make_walk(view), height_m=STATURE, **kw)
        return any("less accurate than from the front" in w for w in r["warnings"])

    assert flagged("back") and not flagged("front")
    events = mg.analyze_coronal(make_walk("back"), height_m=STATURE)["events"]
    by_hand = {k: events[k] for k in ("left_hs", "left_to", "right_hs", "right_to")}
    assert not flagged("back", events=by_hand)


def test_implausible_double_support_is_left_out_only_when_automatic(monkeypatch):
    data = make_walk("front")
    usual = mg.analyze_coronal(data, height_m=STATURE)["double_support"]
    events = copy.deepcopy(mg.detect_coronal_events(data)["events"])
    events["right_to"][2]["time"] += 0.15        # still paired with its heel strike
    by_hand = {k: events[k] for k in ("left_hs", "left_to", "right_hs", "right_to")}
    kept = mg.analyze_coronal(data, height_m=STATURE, events=by_hand)
    assert kept["double_support"]["n"] == usual["n"]
    assert kept["double_support"]["mean_s"] > usual["mean_s"]

    monkeypatch.setattr("myogait.coronal._detect", lambda c: by_hand)
    auto = mg.analyze_coronal(data, height_m=STATURE)
    assert auto["double_support"]["n"] == usual["n"] - 1
    assert auto["double_support"]["mean_s"] == pytest.approx(usual["mean_s"], abs=0.01)
    assert any("left out as implausible" in w for w in auto["warnings"])
