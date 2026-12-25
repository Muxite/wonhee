"""edit/mask.py:logo_mask (AUT-461 poster layers spec)."""
import numpy as np

from wonhee.edit import mask as mk


def flat_logo(size=200, tol_safe=True):
    """A synthetic flat-vector logo: a dark ring on a uniform light background (no photo noise)."""
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - size / 2, yy - size / 2)
    im = np.full((size, size, 3), (235, 240, 250), np.uint8)
    im[(r > size * 0.28) & (r < size * 0.38)] = (20, 30, 90)
    return im


def test_logo_mask_separates_the_mark_from_a_flat_background():
    im = flat_logo()
    m = mk.logo_mask(im)
    assert m.shape == im.shape[:2]
    assert m.max() > 0.9 and m.min() < 0.1
    # the ring itself (mid-radius) is kept; the corners (background) are not
    assert m[100, 100 + 33] > 0.8  # on the ring
    assert m[2, 2] < 0.1  # a corner, far from the ring


def test_logo_mask_trusts_real_transparency_instead_of_flood_filling():
    size = 120
    rgba = np.zeros((size, size, 4), np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    inside = np.hypot(xx - size / 2, yy - size / 2) < size * 0.4
    rgba[inside] = (10, 10, 10, 255)
    m = mk.logo_mask(rgba)
    assert m[size // 2, size // 2] > 0.9
    assert m[2, 2] < 0.1


def test_logo_mask_ignores_a_gradient_background_via_fixed_range():
    """A background that drifts smoothly from corner to corner must not leak the flood-fill into the mark (the
    bug a floating-range flood-fill would have: AUT-461)."""
    size = 160
    yy, xx = np.mgrid[0:size, 0:size]
    grad = (200 + (xx + yy) / (2 * size) * 50).astype(np.uint8)
    im = np.stack([grad, grad, np.full_like(grad, 255)], axis=-1)
    r = np.hypot(xx - size / 2, yy - size / 2)
    im[(r > size * 0.25) & (r < size * 0.35)] = (10, 20, 100)
    m = mk.logo_mask(im)
    assert m[size // 2, size // 2 + size // 3 - 2] > 0.7  # on the ring
    assert m[2, 2] < 0.2  # the gradient corner stayed background
