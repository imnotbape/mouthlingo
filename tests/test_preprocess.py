"""vision/preprocess.py 단위 테스트."""
import cv2
import numpy as np
import pytest

from mouthlingo.vision import preprocess as pp


def _checker(size: int = 128, cell: int = 8) -> np.ndarray:
    """선명한 체커보드 흑백 영상."""
    yy, xx = np.indices((size, size))
    return (((yy // cell + xx // cell) % 2) * 255).astype(np.uint8)


def _dark_color(size: int = 64) -> np.ndarray:
    """한쪽이 어두운 저대비 컬러 영상."""
    grad = np.tile(np.linspace(20, 70, size), (size, 1)).astype(np.uint8)
    return cv2.merge((grad, grad, grad))


def _texture(size: int = 128) -> np.ndarray:
    """세밀한 질감이 있는 선명한 흑백 영상(고정 시드 잡음)."""
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (size, size)).astype(np.uint8)
    return cv2.GaussianBlur(noise, (5, 5), 1)


# --- 조명 보정 ---------------------------------------------------------------
def test_clahe_keeps_shape_dtype_and_raises_contrast():
    img = _dark_color()
    out = pp.apply_clahe(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert pp.brightness_stats(out)["std"] > pp.brightness_stats(img)["std"]


def test_clahe_gray_input():
    g = _dark_color()[:, :, 0]
    assert pp.apply_clahe(g).shape == g.shape


def test_global_equalize_spreads_histogram():
    img = _dark_color()
    out = pp.apply_global_equalize(img)
    gray = pp.to_gray(out)
    assert gray.max() - gray.min() > 200


def test_gamma_brightens_and_darkens():
    img = np.full((10, 10), 100, np.uint8)
    assert pp.apply_gamma(img, 2.0).mean() > 100
    assert pp.apply_gamma(img, 0.5).mean() < 100
    assert np.array_equal(pp.apply_gamma(img, 1.0), img)
    with pytest.raises(ValueError):
        pp.apply_gamma(img, 0)


def test_correct_lighting_methods_and_purity():
    img = _dark_color()
    before = img.copy()
    for m in ("clahe", "global", "none"):
        assert pp.correct_lighting(img, method=m).shape == img.shape
    assert pp.correct_lighting(img, gamma=1.5).shape == img.shape
    assert np.array_equal(img, before)  # 입력 불변
    with pytest.raises(ValueError):
        pp.correct_lighting(img, method="unknown")


# --- 흐림 감지 ---------------------------------------------------------------
def test_low_freq_mask_center():
    m = pp.low_freq_mask((100, 100), 0.1)
    assert m[50, 50] and not m[0, 0]


def test_fft_score_drops_when_blurred():
    sharp = _texture()
    blurred = cv2.GaussianBlur(sharp, (15, 15), 5)
    assert pp.blur_score(sharp) > pp.blur_score(blurred)
    assert 0.0 <= pp.high_freq_ratio(sharp) <= 1.0


def test_laplacian_variance_drops_when_blurred():
    sharp = _texture()
    blurred = cv2.GaussianBlur(sharp, (15, 15), 5)
    assert pp.laplacian_variance(sharp) > pp.laplacian_variance(blurred)


def test_flat_image_scores_zero():
    flat = np.full((32, 32), 128, np.uint8)
    assert pp.blur_score(flat) == 0.0
    assert pp.laplacian_variance(flat) == 0.0


def test_is_blurry_threshold():
    sharp = _texture()
    blurred = cv2.GaussianBlur(sharp, (31, 31), 10)
    assert pp.is_blurry(sharp)[0] is False
    assert pp.is_blurry(blurred)[0] is True


def test_fft_score_independent_of_brightness():
    sharp = _checker().astype(np.float64) * 0.5
    a = pp.blur_score(sharp.astype(np.uint8))
    b = pp.blur_score((sharp + 100).astype(np.uint8))
    assert a == pytest.approx(b, rel=1e-6)


def test_fft_score_monotonic_with_blur_strength():
    sharp = _texture()
    scores = [pp.blur_score(cv2.GaussianBlur(sharp, (0, 0), s)) for s in (0.5, 1.5, 3.0)]
    assert scores[0] > scores[1] > scores[2]


# --- 밝기 통계 ---------------------------------------------------------------
def test_brightness_stats():
    img = np.zeros((10, 10, 3), np.uint8)
    img[:, 5:] = 200
    s = pp.brightness_stats(img)
    assert s["mean"] == pytest.approx(100, abs=1)
    assert s["std"] == pytest.approx(100, abs=1)
