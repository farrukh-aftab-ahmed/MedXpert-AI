import numpy as np
import pytest
from src.data.preprocessing import apply_clahe, normalize_image, resize_image


class TestPreprocessing:
    def test_resize_preserves_dtype(self):
        img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        resized = resize_image(img, target_size=(224, 224))
        assert resized.shape[:2] == (224, 224)
        assert resized.dtype == np.uint8

    def test_normalize_scales_to_unit_range(self):
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        normed = normalize_image(img)
        assert normed.min() >= 0.0
        assert normed.max() <= 1.0
        assert normed.dtype == np.float32

    def test_clahe_does_not_change_shape(self):
        img = np.random.randint(0, 255, (224, 224), dtype=np.uint8)
        enhanced = apply_clahe(img)
        assert enhanced.shape == img.shape

    def test_normalize_black_image(self):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        normed = normalize_image(img)
        assert np.allclose(normed, 0.0)
