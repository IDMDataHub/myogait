"""Sapiens pose extractors (Meta AI, ECCV 2024).

Loads Sapiens TorchScript (.pt2) models directly with ``torch.jit.load()``.
No external ``sapiens_inference`` dependency required.  Models are
downloaded automatically from Facebook's official HuggingFace repos
on first use.

Model output: ``(1, 308, 256, 192)`` heatmaps for 308 Goliath keypoints.
Converted to 17 COCO keypoints via argmax on selected heatmaps.
Full 308 Goliath keypoints are also returned as auxiliary data.

Available models
----------------
=========  ======  ============  ======================================
 Name       Params  AP (Goliath)  HuggingFace repo
=========  ======  ============  ======================================
 0.3b       336 M   57.3          facebook/sapiens-pose-0.3b-torchscript
 0.6b       664 M   60.9          facebook/sapiens-pose-0.6b-torchscript
 1b         1.1 B   63.9          facebook/sapiens-pose-1b-torchscript
=========  ======  ============  ======================================

References
----------
- Paper: Rawal et al., "Sapiens: Foundation for Human Vision Models",
  ECCV 2024. https://arxiv.org/abs/2408.12569
- Code:  https://github.com/facebookresearch/sapiens
- Models: https://huggingface.co/collections/facebook/sapiens-66d22047daa6402d565cb2fc
"""

import hashlib
import logging
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .base import BasePoseExtractor, ensure_xpu_torch, letterbox_resize
from ..constants import COCO_LANDMARK_NAMES, GOLIATH_TO_COCO

logger = logging.getLogger(__name__)

# Input resolution expected by the model
_INPUT_H, _INPUT_W = 1024, 768

# Padding ratio around detected bounding box (20% on each side)
_BBOX_PAD_RATIO = 0.20

# ImageNet normalization
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Local paths searched before downloading
_DEFAULT_MODEL_PATHS = [
    Path.home() / ".myogait" / "models",
    Path.cwd() / "models",
]

# ── Model registry ───────────────────────────────────────────────────
# Each entry: (filename, HuggingFace repo_id)

_MODELS = {
    "0.3b": (
        "sapiens_0.3b_goliath_best_goliath_AP_573_torchscript.pt2",
        "facebook/sapiens-pose-0.3b-torchscript",
    ),
    "0.6b": (
        "sapiens_0.6b_goliath_best_goliath_AP_609_torchscript.pt2",
        "facebook/sapiens-pose-0.6b-torchscript",
    ),
    "1b": (
        "sapiens_1b_goliath_best_goliath_AP_639_torchscript.pt2",
        "facebook/sapiens-pose-1b-torchscript",
    ),
}

# Optional integrity metadata from environment variables.
_MODEL_SHA256 = {
    "0.3b": os.getenv("MYOGAIT_SAPIENS_03B_SHA256"),
    "0.6b": os.getenv("MYOGAIT_SAPIENS_06B_SHA256"),
    "1b": os.getenv("MYOGAIT_SAPIENS_1B_SHA256"),
}
_MODEL_REVISIONS = {
    "0.3b": os.getenv("MYOGAIT_SAPIENS_03B_REVISION", "main"),
    "0.6b": os.getenv("MYOGAIT_SAPIENS_06B_REVISION", "main"),
    "1b": os.getenv("MYOGAIT_SAPIENS_1B_REVISION", "main"),
}
_STRICT_MODEL_CHECKSUM = os.getenv("MYOGAIT_STRICT_MODEL_CHECKSUM", "").strip().lower() in {
    "1", "true", "yes", "on"
}

# Back-compat alias used in tests
_MODEL_FILENAMES = {k: v[0] for k, v in _MODELS.items()}


def _sha256_file(path: str) -> str:
    """Compute SHA256 checksum of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_model_integrity(path: str, expected_sha256: Optional[str], label: str) -> None:
    """Verify model checksum when configured.

    If no expected checksum is configured, behavior depends on
    ``MYOGAIT_STRICT_MODEL_CHECKSUM``.
    """
    if not expected_sha256:
        msg = (
            f"No SHA256 configured for {label} at {path}. "
            "Set env var to enable checksum verification."
        )
        if _STRICT_MODEL_CHECKSUM:
            raise RuntimeError(msg)
        logger.warning(msg)
        return

    actual_sha256 = _sha256_file(path)
    if actual_sha256.lower() != expected_sha256.lower():
        raise RuntimeError(
            f"Checksum mismatch for {label}: expected {expected_sha256}, got {actual_sha256}"
        )


def download_model(model_size: str = "0.3b", dest: Optional[str] = None) -> str:
    """Download a Sapiens model from Facebook's HuggingFace repo.

    Models are hosted publicly by Meta at
    ``huggingface.co/facebook/sapiens-pose-*-torchscript``.

    Parameters
    ----------
    model_size : str
        Model variant: ``"0.3b"``, ``"0.6b"``, or ``"1b"``.
    dest : str, optional
        Destination directory (default ``~/.myogait/models/``).

    Returns
    -------
    str
        Path to the downloaded model file.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError(
            "huggingface-hub is required for model download. "
            "Install with: pip install huggingface-hub"
        )

    if model_size not in _MODELS:
        raise ValueError(
            f"Unknown model size '{model_size}'. "
            f"Available: {', '.join(_MODELS.keys())}"
        )

    filename, repo_id = _MODELS[model_size]
    revision = _MODEL_REVISIONS[model_size]
    expected_sha256 = _MODEL_SHA256[model_size]
    dest_dir = dest or str(Path.home() / ".myogait" / "models")

    if revision in {"main", "master"}:
        logger.warning(
            "Sapiens %s is using mutable HuggingFace revision '%s'. "
            "Set MYOGAIT_SAPIENS_%s_REVISION to a commit hash for strict pinning.",
            model_size,
            revision,
            model_size.replace(".", "").upper(),
        )

    logger.info(
        f"Downloading Sapiens {model_size} from {repo_id} "
        f"(revision={revision}) to {dest_dir}..."
    )
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=dest_dir,
        revision=revision,
    )
    _verify_model_integrity(path, expected_sha256, f"sapiens-{model_size}")
    logger.info(f"Downloaded: {path}")
    return path


def _find_model(model_size: str, model_path: Optional[str] = None) -> str:
    """Find model file on disk; auto-download on first use."""
    if model_path and Path(model_path).exists():
        return model_path

    if model_size not in _MODELS:
        raise ValueError(
            f"Unknown Sapiens model size '{model_size}'. "
            f"Available: {', '.join(_MODELS.keys())}"
        )

    filename = _MODELS[model_size][0]
    expected_sha256 = _MODEL_SHA256[model_size]

    # Search local paths
    for d in _DEFAULT_MODEL_PATHS:
        p = d / filename
        if p.exists():
            _verify_model_integrity(str(p), expected_sha256, f"sapiens-{model_size}")
            return str(p)

    # Auto-download from HuggingFace
    logger.info(
        f"Sapiens {model_size} not found locally — "
        f"downloading from HuggingFace (first use only)..."
    )
    try:
        return download_model(model_size)
    except ImportError:
        raise FileNotFoundError(
            f"Sapiens {model_size} model not found locally and "
            f"huggingface-hub is not installed for auto-download. "
            f"Install with: pip install huggingface-hub\n"
            f"Or download manually:\n"
            f"  myogait download sapiens-{model_size}\n"
            f"Searched: {[str(d / filename) for d in _DEFAULT_MODEL_PATHS]}"
        )
    except Exception as e:
        raise FileNotFoundError(
            f"Sapiens {model_size} model not found. "
            f"Auto-download failed: {e}\n"
            f"Download manually with: myogait download sapiens-{model_size}\n"
            f"Searched: {[str(d / filename) for d in _DEFAULT_MODEL_PATHS]}"
        )


def _get_device():
    """Select the best available device: CUDA > XPU (Intel Arc) > CPU."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def _preprocess(frame_bgr: np.ndarray):
    """Letterbox-resize, normalize, and convert to tensor.

    Returns
    -------
    tensor : torch.Tensor
        (1, 3, H, W) normalized input tensor.
    pad_info : tuple
        (pad_left, pad_top, content_w, content_h) describing where the
        actual image content sits inside the letterboxed canvas.
    """
    import torch

    img, pad_left, pad_top, content_w, content_h = letterbox_resize(
        frame_bgr, _INPUT_W, _INPUT_H,
    )
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - _MEAN) / _STD
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)
    return tensor, (pad_left, pad_top, content_w, content_h)


def _subpixel_offset(hm: np.ndarray, y: int, x: int) -> tuple:
    """Offset (dy, dx) of the true maximum from the highest heatmap pixel.

    Fits a parabola to the logarithm of the three values around the peak, on
    each axis: exact for a Gaussian peak.  At most half a pixel; zero on the
    border or when the peak is not a strict positive maximum.
    """
    out = []
    for k, n, line in ((y, hm.shape[0], hm[:, x]), (x, hm.shape[1], hm[y])):
        delta = 0.0
        if 0 < k < n - 1:
            a, b, c = (float(v) for v in line[k - 1:k + 2])
            if min(a, b, c) > 0:
                a, b, c = np.log([a, b, c])
                curve = a - 2 * b + c
                if curve < 0:
                    delta = float(np.clip(0.5 * (a - c) / curve, -0.5, 0.5))
        out.append(delta)
    return tuple(out)


def _forward(model, tensor, half_precision: bool = False):
    """Run the model without gradients, optionally in 16-bit arithmetic."""
    import torch

    with torch.no_grad():
        if half_precision and tensor.device.type != "cpu":
            with torch.autocast(tensor.device.type, dtype=torch.float16):
                return model(tensor)
        return model(tensor)


def _heatmaps_to_coco(heatmaps: np.ndarray, pad_info: tuple,
                      subpixel: bool = False) -> np.ndarray:
    """Convert selected Goliath heatmaps to (17, 3) COCO keypoints.

    Coordinates are returned normalised to the *content* region
    (i.e. excluding letterbox padding), so they map directly to [0, 1]
    of the original input image.
    """
    pad_left, pad_top, content_w, content_h = pad_info
    n_kp, hm_h, hm_w = heatmaps.shape
    landmarks = np.full((17, 3), np.nan)

    for goliath_idx, coco_idx in GOLIATH_TO_COCO.items():
        if goliath_idx >= n_kp:
            continue
        hm = heatmaps[goliath_idx]
        flat_idx = np.argmax(hm)
        y_hm, x_hm = np.unravel_index(flat_idx, (hm_h, hm_w))
        conf = float(hm[y_hm, x_hm])
        if subpixel:
            dy, dx = _subpixel_offset(hm, y_hm, x_hm)
            y_hm, x_hm = y_hm + dy, x_hm + dx
        # heatmap pixel → model-input pixel → content-normalised
        x_input = x_hm / hm_w * _INPUT_W
        y_input = y_hm / hm_h * _INPUT_H
        x_norm = max(0.0, min(1.0, (x_input - pad_left) / content_w))
        y_norm = max(0.0, min(1.0, (y_input - pad_top) / content_h))
        landmarks[coco_idx] = [x_norm, y_norm, max(0.0, min(1.0, conf))]

    return landmarks


def _heatmaps_to_all(heatmaps: np.ndarray, pad_info: tuple,
                     subpixel: bool = False) -> np.ndarray:
    """Convert all (N, hm_h, hm_w) heatmaps to (N, 3) keypoints.

    Same letterbox-aware remapping as :func:`_heatmaps_to_coco`.
    """
    pad_left, pad_top, content_w, content_h = pad_info
    n_kp, hm_h, hm_w = heatmaps.shape
    landmarks = np.full((n_kp, 3), np.nan)

    for i in range(n_kp):
        hm = heatmaps[i]
        flat_idx = np.argmax(hm)
        y_hm, x_hm = np.unravel_index(flat_idx, (hm_h, hm_w))
        conf = float(hm[y_hm, x_hm])
        if subpixel:
            dy, dx = _subpixel_offset(hm, y_hm, x_hm)
            y_hm, x_hm = y_hm + dy, x_hm + dx
        x_input = x_hm / hm_w * _INPUT_W
        y_input = y_hm / hm_h * _INPUT_H
        x_norm = max(0.0, min(1.0, (x_input - pad_left) / content_w))
        y_norm = max(0.0, min(1.0, (y_input - pad_top) / content_h))
        landmarks[i] = [x_norm, y_norm, max(0.0, min(1.0, conf))]

    return landmarks


# ── Person detection + crop ──────────────────────────────────────────


class _PersonDetector:
    """Lazy-loaded YOLOv8n person detector for top-down pose estimation.

    Detects the largest person bounding box in a frame so that Sapiens
    receives a cropped image where the person fills the field of view.
    """

    def __init__(self):
        self._model = None

    def setup(self):
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError:
            logger.warning(
                "ultralytics not installed — Sapiens will run on full frames. "
                "Install with: pip install ultralytics"
            )
            return
        self._model = YOLO("yolov8n.pt")
        logger.info("Person detector (YOLOv8n) loaded for Sapiens crop.")

    def detect(self, frame_rgb: np.ndarray):
        """Return (x1, y1, x2, y2) of largest person, or None."""
        if self._model is None:
            return None
        results = self._model(frame_rgb, classes=[0], verbose=False)
        if not results or len(results[0].boxes) == 0:
            return None
        # Pick the largest bounding box (by area)
        boxes = results[0].boxes
        areas = (boxes.xyxy[:, 2] - boxes.xyxy[:, 0]) * (boxes.xyxy[:, 3] - boxes.xyxy[:, 1])
        best = int(areas.argmax())
        return boxes.xyxy[best].cpu().numpy().astype(int)  # [x1, y1, x2, y2]

    def teardown(self):
        self._model = None
        self.release_gpu_memory()


def _crop_and_pad(frame_bgr: np.ndarray, bbox, pad_ratio=_BBOX_PAD_RATIO):
    """Crop frame around bbox with padding.  Returns (crop, x_off, y_off, scale_x, scale_y)."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1

    # Add padding
    pad_x = int(bw * pad_ratio)
    pad_y = int(bh * pad_ratio)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)

    crop = frame_bgr[y1:y2, x1:x2]
    return crop, x1, y1, (x2 - x1), (y2 - y1)


def _remap_landmarks(landmarks: np.ndarray, x_off, y_off, crop_w, crop_h, frame_w, frame_h):
    """Remap landmarks from crop-normalized [0,1] to frame-normalized [0,1]."""
    out = landmarks.copy()
    for i in range(len(out)):
        if np.isnan(out[i, 0]):
            continue
        # crop-local pixel → frame pixel → frame-normalized
        out[i, 0] = (out[i, 0] * crop_w + x_off) / frame_w
        out[i, 1] = (out[i, 1] * crop_h + y_off) / frame_h
    return out


# Shared person detector instance (lazy, one per process)
_person_detector = _PersonDetector()


# ── Extractors ───────────────────────────────────────────────────────

def _make_sapiens_extractor(name, model_size, label):
    """Factory to avoid duplicating the extractor class body."""

    class _SapiensExtractor(BasePoseExtractor):
        __doc__ = (
            f"Sapiens {label} — {model_size.upper()} parameters.\n\n"
            f"Loads ``{_MODELS[model_size][0]}`` from\n"
            f"``{_MODELS[model_size][1]}`` (auto-downloaded on first use).\n\n"
            f"Reference: Rawal et al., *Sapiens: Foundation for Human "
            f"Vision Models*, ECCV 2024.\n"
            f"https://arxiv.org/abs/2408.12569"
        )

        landmark_names = COCO_LANDMARK_NAMES
        n_landmarks = 17
        is_coco_format = True

        def __init__(self, model_path: Optional[str] = None,
                     subpixel: bool = False, half_precision: bool = False,
                     **kwargs):
            # Both options are off by default so that results stay identical
            # to those of earlier versions.
            self.subpixel = subpixel
            self.half_precision = half_precision
            self.name = name
            self.model_path = model_path
            self._model = None
            self._device = None
            self._model_size = model_size

        def setup(self):
            try:
                import torch
            except ImportError:
                raise ImportError(
                    "PyTorch is required for Sapiens. Install with:\n"
                    "  pip install myogait[sapiens]\n"
                    "For Intel Arc / Xe GPU acceleration on Windows:\n"
                    "  pip install torch --index-url "
                    "https://download.pytorch.org/whl/xpu"
                )
            # Auto-upgrade CPU torch to XPU on Windows (Intel Arc)
            ensure_xpu_torch()
            # Load IPEX if available (enables XPU device for Intel Arc)
            try:
                import intel_extension_for_pytorch  # noqa: F401
            except ImportError:
                pass
            path = _find_model(self._model_size, self.model_path)
            self._device = _get_device()
            logger.info(
                f"Loading Sapiens {label} from {path} on {self._device}..."
            )
            self._model = torch.jit.load(path, map_location=self._device)
            self._model.eval()
            # Initialize person detector for top-down crop
            _person_detector.setup()
            logger.info(f"Sapiens {label} ready.")

        def teardown(self):
            self._model = None
            self._device = None
            self.release_gpu_memory()

        def process_frame(self, frame_rgb: np.ndarray) -> Optional[dict]:
            if self._model is None:
                self.setup()

            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            h_frame, w_frame = frame_bgr.shape[:2]

            # Top-down: detect person and crop before Sapiens
            bbox = _person_detector.detect(frame_rgb)
            if bbox is None:
                # No person detected — skip this frame entirely
                return None
            crop, x_off, y_off, crop_w, crop_h = _crop_and_pad(frame_bgr, bbox)
            tensor, pad_info = _preprocess(crop)

            tensor = tensor.to(self._device)

            out = _forward(self._model, tensor, self.half_precision)

            heatmaps = out[0].float().cpu().numpy()
            coco_lm = _heatmaps_to_coco(heatmaps, pad_info, self.subpixel)
            all_lm = _heatmaps_to_all(heatmaps, pad_info, self.subpixel)

            # Remap from crop-normalized to frame-normalized coordinates
            coco_lm = _remap_landmarks(coco_lm, x_off, y_off, crop_w, crop_h, w_frame, h_frame)
            all_lm = _remap_landmarks(all_lm, x_off, y_off, crop_w, crop_h, w_frame, h_frame)

            return {
                "landmarks": coco_lm,
                "auxiliary_goliath308": all_lm,
            }

    _SapiensExtractor.__name__ = f"Sapiens{label.replace(' ', '')}Extractor"
    _SapiensExtractor.__qualname__ = _SapiensExtractor.__name__
    return _SapiensExtractor


SapiensQuickExtractor = _make_sapiens_extractor(
    "sapiens-quick", "0.3b", "0.3B"
)
SapiensMidExtractor = _make_sapiens_extractor(
    "sapiens-mid", "0.6b", "0.6B"
)
SapiensTopExtractor = _make_sapiens_extractor(
    "sapiens-top", "1b", "1B"
)
