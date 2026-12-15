"""Tests the shifted and mirrored copies used for test-time augmentation."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "worker"))

from classify import MAX_VIEWS, SHIFTS, augmented  # noqa: E402

IMAGES = np.random.default_rng(0).integers(0, 256, (3, 32, 32, 3), dtype=np.uint8)


def test_first_view_is_the_original_and_second_is_mirrored():
    first, second = list(augmented(IMAGES, 2))
    assert np.array_equal(first, IMAGES)
    assert np.array_equal(second, IMAGES[:, :, ::-1])


def test_every_view_keeps_the_image_size_and_is_different():
    views = list(augmented(IMAGES, MAX_VIEWS))
    assert len(views) == MAX_VIEWS == 162
    assert all(v.shape == IMAGES.shape for v in views)
    assert len({v.tobytes() for v in views}) == MAX_VIEWS


def test_small_shifts_come_first():
    assert SHIFTS[0] == (0, 0)
    distances = [abs(dy) + abs(dx) for dy, dx in SHIFTS]
    assert distances == sorted(distances) and max(distances) == 8
