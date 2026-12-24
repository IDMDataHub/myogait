"""Sub-pixel heatmap decoding and half precision of the Sapiens extractors."""
import numpy as np
import pytest

from myogait.models.sapiens import (
    _INPUT_H, _INPUT_W, _forward, _heatmaps_to_all, _subpixel_offset)

FULL = (0, 0, _INPUT_W, _INPUT_H)


def gaussian(y, x, h=256, w=192, sigma=2.0):
    yy, xx = np.mgrid[:h, :w]
    return np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2)).astype(np.float32)


@pytest.mark.parametrize("y,x", [(100.3, 50.4), (100.0, 50.0), (30.76, 149.55)])
def test_subpixel_recovers_a_gaussian_peak(y, x):
    hm = gaussian(y, x)[None]
    fine = _heatmaps_to_all(hm, FULL, subpixel=True)[0]
    assert fine[0] * 192 == pytest.approx(x, abs=0.01)
    assert fine[1] * 256 == pytest.approx(y, abs=0.01)


def test_default_decoding_is_unchanged():
    got = _heatmaps_to_all(gaussian(100.3, 50.4)[None], FULL)[0]
    assert got[0] * 192 == pytest.approx(50)
    assert got[1] * 256 == pytest.approx(100)


def test_offset_is_zero_when_undefined():
    assert _subpixel_offset(gaussian(0, 0), 0, 0) == (0.0, 0.0)
    assert _subpixel_offset(np.zeros((8, 8)), 4, 4) == (0.0, 0.0)
    assert _subpixel_offset(np.ones((8, 8)), 4, 4) == (0.0, 0.0)


def test_half_precision_is_ignored_on_cpu():
    torch = pytest.importorskip("torch")
    out = _forward(lambda t: t * 2, torch.ones(1, 3), half_precision=True)
    assert out.dtype == torch.float32 and float(out.sum()) == 6.0


@pytest.mark.parametrize("name", ["sapiens-quick", "sapiens2-quick"])
def test_extractors_accept_the_options(name):
    from myogait.models import get_extractor
    assert get_extractor(name).subpixel is False
    e = get_extractor(name, subpixel=True, half_precision=True)
    assert e.subpixel and e.half_precision
