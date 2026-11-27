import numpy as np
import pytest

from heatnet.vit4ts import scoring
from heatnet.vit4ts.detect import Vit4tsConfig, detect, score
from heatnet.vit4ts.encoders import GRID, PixelPatchEncoder, make_encoder
from heatnet.vit4ts.render import render_windows, window_starts


def test_window_starts_only_full_windows():
    assert window_starts(10, 4, 3) == [0, 3, 6]
    assert window_starts(3, 4, 1) == []


def test_render_shape_and_shared_y_range():
    x = np.r_[np.zeros(8), np.ones(8)]
    imgs, starts = render_windows(x, window=8, stride=8, size=32)
    assert starts == [0, 8] and imgs[0].shape == (32, 32, 3) and imgs[0].dtype == np.uint8
    # flat line at the bottom vs at the top of the shared range: ink in different rows
    ink_rows = [np.flatnonzero((im.min(axis=2) < 128).any(axis=1)) for im in imgs]
    assert ink_rows[0].min() > ink_rows[1].max()


def test_pixel_encoder_output_and_determinism():
    imgs, _ = render_windows(np.sin(np.arange(64) / 3), 32, 16)
    enc = PixelPatchEncoder()
    a, b = enc.encode(imgs), enc.encode(imgs)
    assert a.shape == (len(imgs), GRID * GRID, 17)
    assert np.array_equal(a, b)


def test_make_encoder_rejects_unknown():
    with pytest.raises(ValueError):
        make_encoder("resnet")


def test_multi_scale_pool_shapes_and_values():
    feats = np.arange(2 * 16 * 1, dtype=float).reshape(2, 16, 1)  # 4x4 grid
    base, k2 = scoring.multi_scale_pool(feats, (2,))
    assert base is feats and k2.shape == (2, 9, 1)
    # top-left 2x2 of window 0 = values 0, 1, 4, 5
    assert k2[0, 0, 0] == pytest.approx(2.5)


def test_cross_patch_dissimilarity_flags_the_odd_patch():
    feats = np.tile(np.array([1.0, 0.0]), (5, 4, 1))
    feats[2, 3] = [0.0, 1.0]  # orthogonal to everything in the median reference
    d = scoring.cross_patch_dissimilarity(feats)
    assert d[2, 3] == pytest.approx(1.0)
    assert np.allclose(np.delete(d.ravel(), 2 * 4 + 3), 0.0)


def test_upsample_bilinear_matches_torch_convention():
    g = np.array([[[0.0, 1.0], [2.0, 3.0]]])
    up = scoring.upsample_bilinear(g, 4)
    # values from torch.nn.functional.interpolate(..., mode="bilinear", align_corners=False)
    expected_row0 = [0.0, 0.25, 0.75, 1.0]
    assert np.allclose(up[0, 0], expected_row0)
    assert np.allclose(up[0, :, 0], [0.0, 0.5, 1.5, 2.0])


def test_fuse_harmonic_exact():
    a = np.full((1, 4), 0.2)
    b = np.full((1, 4), 0.6)
    fused = scoring.fuse_harmonic([a, b], side=2)
    assert np.allclose(fused, 2 / (1 / 0.2 + 1 / 0.6))  # = 0.3


def test_to_timeseries_maps_columns_and_averages_overlap():
    fused = np.zeros((2, 4))
    fused[0] = [1.0, 2.0, 1.0, 2.0]  # 2x2 grid: column scores 1 and 2 (quantile over identical rows)
    fused[1] = [3.0, 3.0, 3.0, 3.0]
    out = scoring.to_timeseries(fused, starts=[0, 2], window=4, length=6, quantile=0.25)
    assert out.tolist() == [1.0, 1.0, 2.5, 2.5, 3.0, 3.0]


def test_ewma_and_threshold():
    assert np.allclose(scoring.ewma(np.array([0.0, 3.0]), span=2), [0.0, 2.0])  # alpha = 2/3
    s = np.zeros(100)
    s[40:45] = 10.0
    assert scoring.threshold_intervals(s, k=2.0) == [[40, 44]]


def test_detect_finds_injected_spike_with_offline_encoder():
    rng = np.random.default_rng(3)
    t = np.arange(1200)
    x = 0.5 + 0.1 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.01, len(t))
    x[700:706] += 0.4
    found = detect(x, PixelPatchEncoder(), Vit4tsConfig())
    assert any(s <= 705 and e >= 700 for s, e in found)
    assert all(e - s < 200 for s, e in found)
    assert found == [[696, 717]]  # measured; the spike is hours 700-705, EWMA smoothing widens it


def test_score_on_too_short_series_is_zero():
    assert score(np.zeros(50), PixelPatchEncoder()).tolist() == [0.0] * 50


def test_threshold_uses_k():
    s = np.zeros(100)
    s[10] = 4.0  # mean 0.54, std 2.21: above mean + 1 std (2.75), below mean + 2 std (4.95)
    s[50:55] = 10.0
    assert scoring.threshold_intervals(s, k=1.0) == [[10, 10], [50, 54]]
    assert scoring.threshold_intervals(s, k=2.0) == [[50, 54]]


def test_threshold_is_relative_to_the_mean():
    s = np.full(100, 10.0)
    s[40:45] = 12.0  # mean 10.1, std 0.436: threshold 10.97 for k = 2
    assert scoring.threshold_intervals(s, k=2.0) == [[40, 44]]
    assert scoring.threshold_intervals(-s, k=2.0) == []  # a dip is not an anomaly score
    assert scoring.threshold_intervals(s + 1000.0, k=2.0) == [[40, 44]]  # shifting all scores changes nothing


def test_cross_patch_dissimilarity_uses_the_best_match_anywhere_in_the_reference():
    feats = np.tile(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]), (5, 1, 1))  # reference positions differ
    feats[1, 0] = [0.0, 1.0]  # unusual position, but it matches reference position 1 exactly
    feats[3, 2] = [1.0, 1.0]  # halfway between: best cosine is 1/sqrt(2)
    d = scoring.cross_patch_dissimilarity(feats)
    expected = np.zeros((5, 3))
    expected[3, 2] = 1.0 - 1.0 / np.sqrt(2.0)
    assert np.allclose(d, expected, atol=1e-12)


def test_multi_scale_pool_matches_an_explicit_loop():
    rng = np.random.default_rng(2)
    feats = rng.normal(size=(3, 36, 5)).astype(np.float32)  # 6 x 6 grid
    grid = feats.reshape(3, 6, 6, 5).astype(float)
    for k, pooled in zip((2, 3), scoring.multi_scale_pool(feats, (2, 3))[1:]):
        out = 6 - k + 1
        expected = np.array([[[grid[n, i:i + k, j:j + k].mean(axis=(0, 1)) for j in range(out)]
                              for i in range(out)] for n in range(3)]).reshape(3, out * out, 5)
        assert pooled.dtype == np.float32
        assert np.allclose(pooled, expected, atol=1e-6)


@pytest.mark.parametrize("src", [2, 12, 13])
def test_upsample_bilinear_matches_torch_for_uneven_ratios(src):
    torch = pytest.importorskip("torch")
    g = np.random.default_rng(src).normal(size=(2, src, src))
    expected = torch.nn.functional.interpolate(torch.tensor(g)[:, None], size=(14, 14), mode="bilinear",
                                               align_corners=False)[:, 0].numpy()
    assert np.allclose(scoring.upsample_bilinear(g, 14), expected, atol=1e-12)
