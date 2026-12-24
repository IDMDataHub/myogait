"""Gait parameters from a coronal (front or back) view of a single camera.

The sagittal pipeline (``run_pipeline``) needs a side view.  This module
handles recordings where the subject walks towards or away from the camera
and measures what that view shows directly:

* gait events (heel strike, toe off), hence double-support time;
* step width, its variability and its left/right asymmetry;
* pelvic obliquity (elevation / drop);
* lateral trunk sway (lean angle and mediolateral shoulder excursion).

    import myogait as mg

    data = mg.extract("front_view.mp4", flip_if_right=False)
    report = mg.analyze_coronal(data, height_m=1.72)
    report["step_width"]["mean_cm"], report["double_support"]["mean_s"]

Method, in short
----------------
*Scale.*  The subject's size in the image changes along the walkway, so every
length is divided by a per-frame scale, taken from the shoulder-to-ankle
height (0.722 of stature during walking, measured with markers).  Feet are not at the depth of the
trunk: with a static camera their own scale is read from the ground plane
(image height of a foot on the floor is linear in its scale).

*Toe off.*  Facing the camera: ankle furthest behind the pelvis, seen as the
highest ankle position relative to the hips.  Seen from behind: the forefoot
leaves its static image position (needs a static camera).

*Heel strike.*  Largest heel-below-toe distance in the swing window that
follows toe off, i.e. the foot pitched up just before contact.  A foot landing
flat or on the forefoot (foot drop, spastic gait) blunts this cue: check the
events, or pass manually annotated ones through ``events=``.

Both cues precede or follow the true event by a stable delay, measured
against optical motion capture and removed (``*_DELAY_S`` constants).

*Turns.*  Frames where the subject turns, or where the tracked size jumps, are
left out.  Every straight pass is analysed on its own (a there-and-back
recording has one front and one back pass), then steps are pooled.

*Sides.*  ``extract`` mirrors a clip when it believes the subject walks to the
right.  In a coronal view this exchanges the anatomical sides, so the
mirroring is undone here.

*Accuracy.*  See ``docs/coronal_view.md``.  Step width and event timing agree
closely with optical motion capture; pelvic obliquity is exploratory.

Sign conventions: obliquity is positive when the LEFT hip is higher; trunk
lean is positive towards the subject's RIGHT; step width is positive when the
feet do not cross.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, filtfilt, find_peaks

from .axis_utils import safe_frame_rate

logger = logging.getLogger(__name__)

__all__ = ["analyze_coronal", "detect_coronal_events", "is_coronal_view"]

#: Shoulder-to-ankle height during walking, as a fraction of stature.
#: Mean of 8 healthy adults with markers (SD between subjects 0.011).
SHOULDER_ANKLE_RATIO = 0.722

#: Cut-off (Hz) for pelvic obliquity: the hips are only a few tens of pixels
#: apart, so landmark noise inflates its range at the general cut-off.
OBLIQUITY_CUTOFF_HZ = 4.0

#: Mean (detected - reference) delay of each cue, in seconds.
HS_DELAY_S = -0.037
TO_DELAY_FRONT_S = 0.050
TO_DELAY_BACK_S = -0.020

#: An automatic double support further than this from the median of the
#: recording (s) comes from a wrong or missing event.
_DS_OUTLIER_S = 0.1

_SIDES = (("left", "LEFT_", "RIGHT_"), ("right", "RIGHT_", "LEFT_"))
_NEEDED = tuple(f"{s}_{j}" for s in ("LEFT", "RIGHT")
                for j in ("SHOULDER", "HIP", "ANKLE", "HEEL", "FOOT_INDEX"))
_EVENTS = ("left_hs", "left_to", "right_hs", "right_to")
_MAX_GAP_S = 0.25
_MAX_SLIDE = 0.10  # metres
_TURN_MARGIN_S = 0.3


# ------------------------------------------------------------------ helpers
def _lowpass(x: np.ndarray, cutoff: float, fps: float) -> np.ndarray:
    if len(x) < 16 or cutoff >= fps / 2:
        return x
    b, a = butter(2, cutoff / (fps / 2))
    return filtfilt(b, a, x)


def _swap_side(name: str) -> str:
    if name.startswith("LEFT_"):
        return "RIGHT_" + name[5:]
    if name.startswith("RIGHT_"):
        return "LEFT_" + name[6:]
    return name


def _pixel_tracks(data: dict) -> tuple[np.ndarray, dict]:
    """Return ``(frame_idx, {landmark: (n, 2) pixels})`` in the ORIGINAL image,
    on a gap-free frame grid (untracked samples are NaN)."""
    frames = data.get("frames") or []
    if not frames:
        raise ValueError("No frames in data. Run extract() first.")
    meta = data.get("meta") or {}
    w, h = float(meta.get("width") or 1), float(meta.get("height") or 1)
    mirrored = (data.get("extraction") or {}).get("was_flipped") is True
    idx = np.array([f.get("frame_idx", i) for i, f in enumerate(frames)], int)
    grid = np.arange(idx.min(), idx.max() + 1)
    tracks = {}
    for name in _NEEDED:
        source = _swap_side(name) if mirrored else name
        xy = np.full((len(grid), 2), np.nan)
        for i, frame in zip(idx, frames):
            lm = (frame.get("landmarks") or {}).get(source)
            if lm and lm.get("x") is not None and lm.get("y") is not None:
                x = float(lm["x"])
                xy[i - grid[0]] = ((1.0 - x if mirrored else x) * w,
                                   float(lm["y"]) * h)
        tracks[name] = xy
    return grid, tracks


def _straight_walks(tracks: dict, fps: float) -> list:
    """Stretches of plausible tracking where the subject does not turn.

    A there-and-back recording gives one stretch per direction.  Stretches
    much shorter than the longest one are dropped.
    """
    max_gap = int(_MAX_GAP_S * fps)
    good = np.where(np.all([np.isfinite(v[:, 0]) for v in tracks.values()], 0))[0]
    if len(good) < fps:
        raise ValueError("Less than one second of shoulders, hips and feet "
                         "tracked together.")
    p = {k: v[good] for k, v in tracks.items()}
    size = (p["LEFT_ANKLE"] + p["RIGHT_ANKLE"]
            - p["LEFT_SHOULDER"] - p["RIGHT_SHOULDER"])[:, 1] / 2
    window = int(fps) | 1
    typical = median_filter(size, window, mode="nearest")
    ok = (size > 0) & (typical > 0) & (np.abs(size - typical) < 0.25 * np.abs(typical))
    # signed shoulder width: shrinks, then changes sign, during a turn
    width = (p["LEFT_SHOULDER"] - p["RIGHT_SHOULDER"])[:, 0]
    width = median_filter(width / np.where(typical > 0, typical, np.nan),
                          int(0.3 * fps) | 1, mode="nearest")
    facing = np.sign(width)
    turning = np.zeros(len(good), bool)
    if ok.any():
        turning = ~(np.abs(width) > 0.7 * np.nanmedian(np.abs(width[ok])))
    keep = ok & ~turning
    if keep.sum() < 2:
        raise ValueError("No stretch of plausible tracking in a coronal view.")
    kept, side = good[keep], facing[keep]
    cuts = np.where((np.diff(kept) > max_gap) | (np.diff(side) != 0))[0] + 1
    turns = good[turning]
    margin = int(_TURN_MARGIN_S * fps)
    runs = []
    for run in np.split(kept, cuts):
        a, b = int(run[0]), int(run[-1]) + 1
        # the steps next to a turn already prepare it
        if len(turns) and np.any((turns < a) & (turns >= a - max_gap)):
            a += margin
        if len(turns) and np.any((turns >= b) & (turns < b + max_gap)):
            b -= margin
        if b - a >= fps:
            runs.append(slice(a, b))
    if not runs:
        raise ValueError("Less than one second of continuous straight walking.")
    longest = max(r.stop - r.start for r in runs)
    return [r for r in runs
            if r.stop - r.start >= max(0.4 * longest, min(longest, 2.0 * fps))]


def _prepare(data: dict, height_m: Optional[float], cutoff: float) -> list:
    """One dictionary of filtered tracks per straight pass."""
    fps = safe_frame_rate(data)
    grid, raw = _pixel_tracks(data)
    return [_prepare_pass(data, grid, raw, run, height_m, cutoff, fps)
            for run in _straight_walks(raw, fps)]


def _prepare_pass(data, grid, raw, run, height_m, cutoff, fps) -> dict:
    grid = grid[run]
    n = np.arange(len(grid))
    p = {}
    for name, xy in raw.items():
        xy = xy[run]
        ok = np.isfinite(xy[:, 0])
        p[name] = np.column_stack([
            _lowpass(np.interp(n, n[ok], xy[ok, j]), cutoff, fps) for j in (0, 1)])
    shoulders = (p["LEFT_SHOULDER"] + p["RIGHT_SHOULDER"]) / 2
    ankles = (p["LEFT_ANKLE"] + p["RIGHT_ANKLE"]) / 2
    hips = (p["LEFT_HIP"] + p["RIGHT_HIP"]) / 2
    size = _lowpass(ankles[:, 1] - shoulders[:, 1], 1.0, fps)
    if np.median(size) <= 0:
        raise ValueError("Subject is not upright in the image.")
    size = np.maximum(size, 0.05 * np.median(size))
    # Lengths are in metres when stature is known, else in statures.
    scale = size / (SHOULDER_ANKLE_RATIO * (height_m or 1.0))
    facing = float(np.median(p["LEFT_HIP"][:, 0] - p["RIGHT_HIP"][:, 0])) > 0
    meta = data.get("meta") or {}
    return {"fps": fps, "unit": 1.0 if height_m else 1 / 1.7, "frames": grid, "p": p, "hips": hips,
            "shoulders": shoulders, "scale": scale,
            "view": "front" if facing else "back",
            "cx": float(meta.get("width") or 1) / 2,
            # an approaching or receding subject implies a static camera
            "depth_range": float(np.percentile(size, 95) / np.percentile(size, 5))}


def is_coronal_view(data: dict) -> bool:
    """True when the subject is seen from the front or the back.

    From the side the ankles spread by a full step, at least twice the
    apparent shoulder width; in a coronal view they stay within it.  On
    BioCV and Myokinesis the ratio was 2.06 or more in 109 side views and
    1.46 or less in 48 front and back views.
    """
    _, p = _pixel_tracks(data)
    width = np.abs(p["LEFT_SHOULDER"][:, 0] - p["RIGHT_SHOULDER"][:, 0])
    spread = np.abs(p["LEFT_ANKLE"][:, 0] - p["RIGHT_ANKLE"][:, 0])
    trunk = np.abs((p["LEFT_HIP"] + p["RIGHT_HIP"] - p["LEFT_SHOULDER"]
                    - p["RIGHT_SHOULDER"])[:, 1]) / 2
    ok = np.isfinite(width) & np.isfinite(spread) & (trunk > 0)
    if not ok.any():
        return False
    return bool(np.percentile(spread[ok] / trunk[ok], 90)
                < 1.7 * np.median(width[ok] / trunk[ok]))


# ------------------------------------------------------------------- events
def _toe_offs_front(c: dict, side: str) -> np.ndarray:
    up = (c["hips"][:, 1] - c["p"][side + "ANKLE"][:, 1]) / c["scale"]
    return find_peaks(up, distance=max(1, int(0.6 * c["fps"])),
                      prominence=0.15 * np.ptp(up))[0]


def _toe_offs_back(c: dict) -> dict:
    fps = c["fps"]
    speed = {}
    for _, side, _o in _SIDES:
        speed[side] = {
            j: np.hypot(*np.gradient(c["p"][side + j], 1 / fps, axis=0).T) / c["scale"]
            for j in ("HEEL", "ANKLE", "FOOT_INDEX")}
    mean = {s: sum(v.values()) / 3 for s, v in speed.items()}
    # apparent speed fades with distance: compare with its local maximum
    env = np.maximum(*[maximum_filter1d(uniform_filter1d(m, 5), int(1.3 * fps))
                       for m in mean.values()])
    hold = max(1, int(0.12 * fps))
    out = {}
    for _, side, _o in _SIDES:
        rel = uniform_filter1d(mean[side], int(0.15 * fps) | 1) / env
        swings = find_peaks(rel, distance=max(1, int(0.6 * fps)),
                            prominence=0.3, height=0.35)[0]
        offs = []
        for k in swings:
            still = speed[side]["FOOT_INDEX"] < 0.5 * env[k]
            j = k
            while j - hold >= 0 and not still[j - hold + 1:j + 1].all():
                j -= 1
            if j - hold >= 0 and k - j < 0.6 * fps:
                offs.append(j)
        out[side] = np.array(offs, int)
    return out


def _detect(c: dict) -> dict:
    fps = c["fps"]
    front = c["view"] == "front"
    back = None if front else _toe_offs_back(c)
    offs = {s: (_toe_offs_front(c, s) if front else back[s]) for _, s, _o in _SIDES}
    delay_to = TO_DELAY_FRONT_S if front else TO_DELAY_BACK_S
    gaps = np.concatenate([np.diff(o) for o in offs.values()])
    gaps = gaps[(gaps > 0.6 * fps) & (gaps < 2.5 * fps)]
    stride = float(np.median(gaps)) if len(gaps) else 1.1 * fps
    events = {}
    for label, side, _o in _SIDES:
        pitch = (c["p"][side + "HEEL"] - c["p"][side + "FOOT_INDEX"])[:, 1] / c["scale"]
        strikes = []
        for k in offs[side]:
            a, b = int(k + 0.20 * stride), int(k + 0.58 * stride)
            if b < len(pitch):
                strikes.append(a + int(np.argmax(pitch[a:b + 1])))
        if len(offs[side]) and strikes:
            # contact that precedes the first toe off, if it is as marked
            k = offs[side][0]
            a, b = int(k - 0.75 * stride), int(k - 0.45 * stride)
            if a >= 1:
                j = a + int(np.argmax(pitch[a:b + 1]))
                floor = np.min(pitch[j:k + 1])
                usual = np.median([pitch[i] for i in strikes]) - floor
                if a < j < b and pitch[j] - floor > 0.6 * usual:
                    strikes.insert(0, j)
        for kind, found, delay in (("hs", strikes, HS_DELAY_S),
                                   ("to", offs[side], delay_to)):
            events[f"{label}_{kind}"] = [
                {"frame": int(round(c["frames"][k] - delay * fps)),
                 "time": round(float(c["frames"][k] / fps - delay), 4),
                 "confidence": 1.0} for k in found]
    return events


def detect_coronal_events(data: dict, cutoff: float = 8.0) -> dict:
    """Detect heel strikes and toe offs in a front or back view.

    Fills ``data["events"]`` in the same format as
    :func:`myogait.detect_events` (``method="coronal"``) and returns *data*.
    Sides are anatomical, whether or not ``extract`` mirrored the clip.
    """
    passes = _prepare(data, None, cutoff)
    data["events"] = _merge_events([_detect(c) for c in passes], passes)
    return data


def _view(passes: list) -> str:
    views = {c["view"] for c in passes}
    return views.pop() if len(views) == 1 else "both"


def _merge_events(found: list, passes: list) -> dict:
    return {"method": "coronal", "fps": passes[0]["fps"], "view": _view(passes),
            **{k: [e for ev in found for e in ev[k]] for k in _EVENTS}}


# --------------------------------------------------------------- parameters
def _stats(values, digits: int = 2) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": round(float(v.mean()), digits),
            "sd": round(float(v.std(ddof=1)), digits) if len(v) > 1 else None,
            "n": int(len(v))}


def _times(events: dict, key: str) -> np.ndarray:
    fps = float(events["fps"])
    return np.array(sorted(
        e["time"] if e.get("time") is not None else e["frame"] / fps
        for e in events.get(key) or []), float)


def _strides(events: dict) -> list:
    """``(start, end)`` of each stride, without those spanning a missed strike."""
    pairs = [(a, b) for key in ("left_hs", "right_hs")
             for hs in [_times(events, key)] for a, b in zip(hs, hs[1:])
             if 0.6 < b - a < 2.5]
    if not pairs:
        return []
    typical = np.percentile([b - a for a, b in pairs], 25)
    return [(a, b) for a, b in pairs if b - a < 1.5 * typical]


def _asymmetry(left, right) -> Optional[float]:
    if left is None or right is None or left + right == 0:
        return None
    return round(100 * abs(left - right) / (0.5 * abs(left + right)), 1)


def _double_support(events: dict) -> dict:
    """Heel strike of one foot to the next toe off of the other one (s)."""
    phases = {"left": [], "right": []}
    share = [b - a for a, b in _strides(events)]
    longest = 0.35 * (float(np.mean(share)) if share else 1.1)
    for lead, trail in (("left", "right"), ("right", "left")):
        strikes, offs = _times(events, f"{lead}_hs"), _times(events, f"{trail}_to")
        for t in strikes:
            nxt = offs[(offs > t - 0.05) & (offs < t + longest)]
            if len(nxt):
                phases[lead].append(max(0.0, float(nxt[0] - t)))
    return {"phases": phases, "strides": share}


def _footprints(c: dict, events: dict) -> tuple[list, bool]:
    """Mediolateral position and relative depth of each foot on the floor."""
    t = c["frames"] / c["fps"]
    prints = []
    for label, side, _o in _SIDES:
        offs = _times(events, f"{label}_to")
        for hs in _times(events, f"{label}_hs"):
            nxt = offs[(offs > hs + 0.3) & (offs < hs + 2.0)]
            end = nxt[0] if len(nxt) else hs + 0.6
            k = (t > hs + 0.1) & (t < hs + 0.5 * (end - hs))
            if k.sum() < 3:
                continue
            foot = (c["p"][side + "ANKLE"][k][:, 0] - c["cx"]) / c["scale"][k]
            # with a static camera a foot that slides is not on the floor
            if c["depth_range"] <= 1.3 or np.ptp(foot) < _MAX_SLIDE * c["unit"]:
                x, y = np.median(c["p"][side + "ANKLE"][k], axis=0)
                prints.append([float(hs), label, x, y, float(np.median(c["scale"][k]))])
    prints.sort(key=lambda q: q[0])
    ground = False
    if len(prints) >= 4 and c["depth_range"] > 1.3:
        y = np.array([q[3] for q in prints])
        s = np.array([q[4] for q in prints])
        slope, icpt = np.polyfit(y, s, 1)
        fit = slope * y + icpt
        if slope > 0 and np.max(np.abs(fit / s - 1)) < 0.25:
            ground = True
            for q, v in zip(prints, fit):
                q[4] = float(v)
    # lateral position in metres (or statures); depth up to the focal length
    return [(h, lab, (x - c["cx"]) / s, 1.0 / s) for h, lab, x, _y, s in prints], ground


def _step_widths(prints: list, facing: bool) -> list:
    """Distance of each footprint to the line joining the two neighbouring
    footprints of the other foot, positive when the feet do not cross."""
    out = []
    for a, b, d in zip(prints, prints[1:], prints[2:]):
        if a[1] == d[1] != b[1] and d[0] - a[0] < 2.5:
            span = d[3] - a[3]
            # equal depths (treadmill, following camera): split by time
            f = ((b[3] - a[3]) / span if abs(span) > 0.05 * a[3]
                 else (b[0] - a[0]) / (d[0] - a[0]))
            lateral = b[2] - (a[2] + np.clip(f, 0, 1) * (d[2] - a[2]))
            to_left = lateral if facing else -lateral
            out.append((b[0], b[1], float(to_left if b[1] == "left" else -to_left)))
    return out


def _per_stride(t, signal, events, detrend=False) -> list:
    """Range of *signal* over every stride, from the heel strikes of both sides."""
    out = []
    for a, b in _strides(events):
        k = (t >= a) & (t <= b)
        if k.sum() > 10 and t[0] <= a and b <= t[-1]:
            x = signal[k]
            if detrend:
                x = x - np.linspace(x[0], x[-1], len(x))
            out.append(float(np.ptp(x)))
    return out


def _within(events: dict, c: dict) -> dict:
    """Events that fall inside one pass."""
    fps = c["fps"]
    a, b = c["frames"][0] / fps - 0.05, c["frames"][-1] / fps + 0.05
    return {k: [{"time": float(t)} for t in _times(events, k) if a <= t <= b]
            for k in _EVENTS}


def _analyze_pass(c: dict, ev: dict, factor: float) -> dict:
    """Per-step and per-stride values of one straight pass."""
    fps, t, front = c["fps"], c["frames"] / c["fps"], c["view"] == "front"
    prints, ground = _footprints(c, ev)
    support = _double_support(ev)

    d = c["p"]["LEFT_HIP"] - c["p"]["RIGHT_HIP"]
    d = np.column_stack([_lowpass(d[:, j], OBLIQUITY_CUTOFF_HZ, fps) for j in (0, 1)])
    obliquity = np.degrees(np.arctan2(-d[:, 1], np.abs(d[:, 0])))
    neutral = float(np.median(obliquity))
    drop = {}
    for label, sign in (("left", 1.0), ("right", -1.0)):
        # contralateral drop in single support: stance hip above the other one
        other = "right" if label == "left" else "left"
        peaks, offs, strikes = [], _times(ev, f"{other}_to"), _times(ev, f"{other}_hs")
        for a in offs:
            nxt = strikes[(strikes > a) & (strikes < a + 1.0)]
            k = (t >= a) & (t <= nxt[0]) if len(nxt) else np.zeros(len(t), bool)
            if k.sum() > 3:
                peaks.append(float(np.max(sign * (obliquity[k] - neutral))))
        drop[label] = peaks

    v = c["shoulders"] - c["hips"]
    to_right = -1.0 if front else 1.0
    lean = np.degrees(np.arctan2(to_right * v[:, 0], -v[:, 1]))
    lateral = to_right * (c["shoulders"][:, 0] - c["cx"]) / c["scale"] * factor
    return {"widths": [(h, s, factor * w) for h, s, w in _step_widths(prints, front)],
            "ground": ground,
            "ds_left": support["phases"]["left"], "ds_right": support["phases"]["right"],
            "strides": support["strides"],
            "obliquity": obliquity, "rom": _per_stride(t, obliquity, ev),
            "drop_left": drop["left"], "drop_right": drop["right"],
            "lean": lean, "lean_rom": _per_stride(t, lean, ev),
            "shift": _per_stride(t, lateral, ev, detrend=True)}


def analyze_coronal(
    data: dict,
    height_m: Optional[float] = None,
    events: Optional[dict] = None,
    cutoff: float = 8.0,
) -> dict:
    """Coronal-plane gait parameters from a front or back view.

    Parameters
    ----------
    data : dict
        Pivot from :func:`myogait.extract` (not normalised or cropped).
    height_m : float, optional
        Stature, needed for lengths in centimetres.  Defaults to
        ``data["subject"]["height_m"]``; without it lengths are given in
        percent of stature (keys ending in ``_pct_height``).
    events : dict, optional
        Events to use instead of the automatic detection, e.g. annotated by
        hand: ``{"left_hs": [{"time": 1.2}, ...], "left_to": ..., ...}``, with
        either ``time`` (s) or ``frame`` for each event.
    cutoff : float
        Low-pass cut-off for landmarks (Hz).

    Returns
    -------
    dict
        ``view`` (``"both"`` for a there-and-back walk), ``passes``,
        ``events``, ``step_width``, ``double_support``,
        ``pelvic_obliquity``, ``trunk_sway``, ``series`` and ``warnings``.
    """
    if height_m is None:
        height_m = (data.get("subject") or {}).get("height_m")
    passes = _prepare(data, height_m, cutoff)
    fps = passes[0]["fps"]
    warnings = []
    if not is_coronal_view(data):
        warnings.append("The subject does not look filmed from the front or the "
                        "back: these parameters are not valid in a side view.")
    model = str((data.get("extraction") or {}).get("model") or "").lower()
    if "mediapipe" in model:
        warnings.append("MediaPipe landmarks: pelvic obliquity is not usable and "
                        "double support is overestimated from the back; prefer "
                        "a Sapiens2 model.")
    if events is None:
        found = [_detect(c) for c in passes]
        ev = _merge_events(found, passes)
        if any(c["view"] == "back" for c in passes):
            warnings.append("Back view: automatic double support is less accurate "
                            "than from the front; check the toe offs by hand.")
        if any(c["view"] == "back" and c["depth_range"] < 1.3 for c in passes):
            warnings.append("Back view without change of size (treadmill or moving "
                            "camera): toe-off detection needs a static camera.")
    else:
        ev = {"method": "user", "fps": fps, "view": _view(passes), **events}
        found = [_within(ev, c) for c in passes]
    n_hs = len(ev.get("left_hs") or []) + len(ev.get("right_hs") or [])
    if n_hs < 4:
        warnings.append(f"Only {n_hs} heel strikes: too few steps for a reliable "
                        "mean, and none for variability.")
    unit, factor = ("cm", 100.0) if height_m else ("pct_height", 100.0)
    parts = [_analyze_pass(c, {"fps": fps, **e}, factor)
             for c, e in zip(passes, found)]

    def pool(key):
        return [v for part in parts for v in part[key]]

    # --- step width
    widths = pool("widths")
    w_all = _stats([w for *_, w in widths])
    w_l = _stats([w for _, s, w in widths if s == "left"])
    w_r = _stats([w for _, s, w in widths if s == "right"])
    cv = None
    if w_all["sd"] is not None and w_all["mean"]:
        cv = round(100 * w_all["sd"] / abs(w_all["mean"]), 1)
    step_width = {f"mean_{unit}": w_all["mean"], f"sd_{unit}": w_all["sd"],
                  "cv_pct": cv, "n": w_all["n"],
                  f"left_{unit}": w_l["mean"], f"right_{unit}": w_r["mean"],
                  "asymmetry_pct": _asymmetry(w_l["mean"], w_r["mean"]),
                  "ground_plane_scale": all(part["ground"] for part in parts)}
    if 0 < w_all["n"] < 10:
        warnings.append(f"Step-width variability rests on {w_all['n']} steps only.")

    # --- double support
    lead_l, lead_r = pool("ds_left"), pool("ds_right")
    if events is None and len(lead_l + lead_r) >= 4:
        usual, n_all = np.median(lead_l + lead_r), len(lead_l + lead_r)
        lead_l, lead_r = ([v for v in side if abs(v - usual) <= _DS_OUTLIER_S]
                          for side in (lead_l, lead_r))
        if n_all > len(lead_l + lead_r):
            warnings.append(f"{n_all - len(lead_l + lead_r)} of {n_all} double supports "
                            "left out as implausible: check the events.")
    ds, ds_l, ds_r = (_stats(v, 3) for v in (lead_l + lead_r, lead_l, lead_r))
    strides = pool("strides")
    stride = float(np.mean(strides)) if strides else None
    pct = None
    if stride and ds_l["mean"] is not None and ds_r["mean"] is not None:
        pct = round(100 * (ds_l["mean"] + ds_r["mean"]) / stride, 1)
    double_support = {
        "mean_s": ds["mean"], "sd_s": ds["sd"], "n": ds["n"],
        "left_leading_s": ds_l["mean"], "right_leading_s": ds_r["mean"],
        "pct_of_stride": pct, "stride_time_s": round(stride, 3) if stride else None}

    # --- pelvis and trunk
    rom, lean_rom, shift = (_stats(pool(k)) for k in ("rom", "lean_rom", "shift"))
    obliquity, lean = (np.concatenate([part[k] for part in parts])
                       for k in ("obliquity", "lean"))
    pelvis = {"rom_deg": rom["mean"], "rom_sd_deg": rom["sd"], "n": rom["n"],
              "mean_deg": round(float(np.median(obliquity)), 2),
              "contralateral_drop_left_stance_deg": _stats(pool("drop_left"))["mean"],
              "contralateral_drop_right_stance_deg": _stats(pool("drop_right"))["mean"]}
    trunk = {"lean_rom_deg": lean_rom["mean"], "lean_rom_sd_deg": lean_rom["sd"],
             "lean_mean_deg": round(float(np.median(lean)), 2),
             f"shoulder_excursion_{unit}": shift["mean"], "n": lean_rom["n"]}
    if (lean_rom["mean"] or 0) > 30 or (rom["mean"] or 0) > 30:
        warnings.append("Implausible trunk or pelvis motion (over 30 deg per "
                        "stride): tracking has failed, discard this recording.")

    for w in warnings:
        logger.warning("analyze_coronal: %s", w)
    times = [c["frames"] / fps for c in passes]
    return {"view": _view(passes), "calibrated": bool(height_m), "events": ev,
            "passes": [{"view": c["view"], "start_s": round(float(t[0]), 3),
                        "end_s": round(float(t[-1]), 3), "n_steps": len(part["widths"])}
                       for c, t, part in zip(passes, times, parts)],
            "step_width": step_width, "double_support": double_support,
            "pelvic_obliquity": pelvis, "trunk_sway": trunk,
            "series": {"time_s": np.concatenate(times).tolist(),
                       "pelvic_obliquity_deg": obliquity.tolist(),
                       "trunk_lean_deg": lean.tolist(),
                       "steps": [{"time_s": h, "side": s, "width": w,
                                  "unit": unit} for h, s, w in widths]},
            "warnings": warnings}
