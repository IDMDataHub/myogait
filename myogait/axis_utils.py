"""Axis and direction utilities for gait analysis.

Provides functions to detect walking direction from foot landmark
orientation, which is more robust than displacement-based methods
and works on treadmills.
"""

import logging

import numpy as np
from scipy.ndimage import uniform_filter1d

logger = logging.getLogger(__name__)

_DEFAULT_FPS = 30.0


def safe_frame_rate(data: dict, default: float = _DEFAULT_FPS) -> float:
    """Return a finite, strictly-positive acquisition rate from a pivot.

    ``data["meta"]["fps"]`` can arrive as ``0``, a negative value, ``None``,
    an empty/absent meta block, or even a non-numeric string. Reading it raw
    caused a ``ZeroDivisionError`` (fps=0), silent zero-cycle output (fps<0),
    or a crash in normalisation (``None``/``"banana"``). Coerce all of those
    to a sane default so event detection and normalisation never blow up on a
    malformed header.
    """
    meta = data.get("meta")
    raw_fps = meta.get("fps", default) if isinstance(meta, dict) else default
    try:
        fps = float(raw_fps)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(fps) or fps <= 0:
        return default
    return fps


def _median_while_stepping(diffs: np.ndarray, separation: np.ndarray,
                           window: int) -> float:
    """Median toe-heel offset over the frames where the legs are moving.

    Before the subject enters the view, or after leaving it, a pose model may
    lock on a bystander or an object.  Those static frames can outnumber the
    walk and would then decide its direction.  Frames count only when the
    spread of the ankle separation, over about one second, reaches 30 % of
    its highest level.  This holds on a treadmill too.

    diffs : (n, 2) toe minus heel x, left and right; separation : (n,)
    left minus right ankle x.  NaN where untracked.
    """
    usable = np.isfinite(diffs).any(axis=1)
    ok = np.isfinite(separation)
    if ok.sum() > window:
        x = np.interp(np.arange(len(separation)), np.where(ok)[0], separation[ok])
        mean = uniform_filter1d(x, window)
        spread = np.sqrt(np.maximum(uniform_filter1d(x * x, window) - mean ** 2, 0))
        stepping = usable & ok & (spread > 0.3 * np.percentile(spread, 95))
        if stepping.sum() >= window // 2:
            usable = stepping
    return float(np.nanmedian(diffs[usable]))


def detect_walking_direction_from_feet(
    data: dict,
    toe_names: tuple = ("LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX"),
    heel_names: tuple = ("LEFT_HEEL", "RIGHT_HEEL"),
    default: str = "right",
) -> str:
    """Detect walking direction from foot orientation (toe vs heel).

    Compares the horizontal position of the toe to the heel for both
    feet across all frames.  If toes are to the right of heels on
    average the subject is walking to the right, and vice versa.

    This method is:

    - **Unit-independent**: works on normalised [0, 1] coords or mm.
    - **Treadmill-compatible**: does not rely on net displacement.
    - **Robust**: uses the median over both feet and the frames where the
      legs move, so a bystander tracked before or after the walk is ignored.

    Parameters
    ----------
    data : dict
        Pivot JSON dict with ``frames`` populated.  Each frame must
        have ``landmarks`` with toe and heel entries.
    toe_names : tuple of str, optional
        Landmark names for left and right toes
        (default ``("LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX")``).
    heel_names : tuple of str, optional
        Landmark names for left and right heels
        (default ``("LEFT_HEEL", "RIGHT_HEEL")``).
    default : str, optional
        Value returned when direction cannot be determined from the feet
        (no frames, or no frame has both a toe and a heel). Defaults to
        ``"right"`` for backward compatibility; pass ``"unknown"`` to let a
        caller fall back to a displacement heuristic instead of silently
        assuming left-to-right (which flips HS/TO on a right-to-left walk
        whenever the feet are occluded).

    Returns
    -------
    str
        ``"right"`` if walking to the right, ``"left"`` if walking
        to the left, or *default* when the feet give no usable signal.
    """
    frames = data.get("frames", [])
    if not frames:
        return default

    def _x(landmarks, name):
        x = (landmarks.get(name) or {}).get("x")
        return np.nan if x is None else float(x)

    diffs, separation = [], []
    for frame in frames:
        lm = frame.get("landmarks") or {}
        diffs.append([_x(lm, toe) - _x(lm, heel)
                      for toe, heel in zip(toe_names, heel_names)])
        separation.append(_x(lm, "LEFT_ANKLE") - _x(lm, "RIGHT_ANKLE"))
    diffs = np.array(diffs, float)
    if not np.isfinite(diffs).any():
        return default

    window = max(5, int(safe_frame_rate(data)) | 1)
    median_diff = _median_while_stepping(diffs, np.array(separation), window)
    direction = "right" if median_diff > 0 else "left"
    logger.debug(
        "Foot direction: median(toe_x - heel_x) = %.4f -> %s",
        median_diff, direction,
    )
    return direction


def detect_walking_direction_from_feet_arrays(
    frames_landmarks: list,
    toe_idx: int = 31,
    heel_idx: int = 29,
    toe_idx_r: int = 32,
    heel_idx_r: int = 30,
) -> str:
    """Detect walking direction from raw landmark arrays.

    Same logic as :func:`detect_walking_direction_from_feet` but
    operates on raw ``(N, 3)`` landmark arrays (used internally during
    extraction before the data dict is built).

    Parameters
    ----------
    frames_landmarks : list of np.ndarray or None
        List of landmark arrays, shape ``(n_landmarks, 3+)``.
    toe_idx, heel_idx : int
        Left toe / heel indices (default MediaPipe 31/29).
    toe_idx_r, heel_idx_r : int
        Right toe / heel indices (default MediaPipe 32/30).

    Returns
    -------
    str
        ``"right"`` or ``"left"``.
    """
    diffs = []
    for lm in frames_landmarks:
        if lm is None:
            continue
        n = lm.shape[0]
        for ti, hi in [(toe_idx, heel_idx), (toe_idx_r, heel_idx_r)]:
            if ti >= n or hi >= n:
                continue
            tx = lm[ti, 0]
            hx = lm[hi, 0]
            if not (np.isnan(tx) or np.isnan(hx)):
                diffs.append(tx - hx)

    if not diffs:
        return "right"

    return "right" if float(np.median(diffs)) > 0 else "left"
