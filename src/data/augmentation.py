"""
Medical image augmentation strategies.

Implements augmentations that are physically plausible for medical imaging,
avoiding transformations that would alter diagnostic features (e.g., no
vertical flips for chest X-rays, controlled rotation ranges).
"""

from __future__ import annotations

import random
from typing import Optional

import cv2
import numpy as np
import torch
from torchvision import transforms


class MedicalAugmentation:
    """
    Medical-domain-aware augmentation pipeline.

    Applies augmentations that preserve diagnostic validity while
    improving model generalization. Each augmentation is applied
    with a configurable probability.

    Args:
        target_size: Output spatial dimensions (H, W).
        mode: Augmentation intensity ('light', 'moderate', 'heavy').
        modality: Imaging modality ('cxr' for chest X-ray, 'retinal' for fundus).
    """

    def __init__(
        self,
        target_size: tuple[int, int] = (224, 224),
        mode: str = "moderate",
        modality: str = "cxr",
    ) -> None:
        self.target_size = target_size
        self.mode = mode
        self.modality = modality
        self._configure_params()

    def _configure_params(self) -> None:
        """Set augmentation parameters based on mode and modality."""
        configs = {
            "light": {
                "rotation_range": 5,
                "brightness_range": 0.05,
                "contrast_range": 0.05,
                "scale_range": (0.95, 1.05),
                "translate_range": 0.03,
                "noise_std": 0.005,
                "flip_prob": 0.0 if self.modality == "cxr" else 0.5,
                "elastic_alpha": 0,
            },
            "moderate": {
                "rotation_range": 10,
                "brightness_range": 0.1,
                "contrast_range": 0.1,
                "scale_range": (0.9, 1.1),
                "translate_range": 0.05,
                "noise_std": 0.01,
                "flip_prob": 0.0 if self.modality == "cxr" else 0.5,
                "elastic_alpha": 20,
            },
            "heavy": {
                "rotation_range": 15,
                "brightness_range": 0.15,
                "contrast_range": 0.15,
                "scale_range": (0.85, 1.15),
                "translate_range": 0.08,
                "noise_std": 0.02,
                "flip_prob": 0.0 if self.modality == "cxr" else 0.5,
                "elastic_alpha": 40,
            },
        }
        self.params = configs[self.mode]

    def random_rotation(
        self, image: np.ndarray, p: float = 0.5
    ) -> np.ndarray:
        """Apply random rotation within the configured range."""
        if random.random() > p:
            return image
        angle = random.uniform(
            -self.params["rotation_range"],
            self.params["rotation_range"],
        )
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(
            image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101
        )

    def random_brightness_contrast(
        self, image: np.ndarray, p: float = 0.5
    ) -> np.ndarray:
        """Apply random brightness and contrast adjustments."""
        if random.random() > p:
            return image

        brightness = 1.0 + random.uniform(
            -self.params["brightness_range"],
            self.params["brightness_range"],
        )
        contrast = 1.0 + random.uniform(
            -self.params["contrast_range"],
            self.params["contrast_range"],
        )

        result = image.astype(np.float32)
        result = result * contrast + (brightness - 1.0) * 255
        return np.clip(result, 0, 255).astype(np.uint8)

    def random_scale_translate(
        self, image: np.ndarray, p: float = 0.5
    ) -> np.ndarray:
        """Apply random scaling and translation."""
        if random.random() > p:
            return image

        h, w = image.shape[:2]
        scale = random.uniform(*self.params["scale_range"])
        tx = random.uniform(
            -self.params["translate_range"] * w,
            self.params["translate_range"] * w,
        )
        ty = random.uniform(
            -self.params["translate_range"] * h,
            self.params["translate_range"] * h,
        )

        matrix = np.array(
            [[scale, 0, tx], [0, scale, ty]], dtype=np.float32
        )
        return cv2.warpAffine(
            image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101
        )

    def random_horizontal_flip(
        self, image: np.ndarray, p: Optional[float] = None
    ) -> np.ndarray:
        """
        Apply random horizontal flip.

        Note: Disabled by default for chest X-rays to preserve
        anatomical laterality (cardiac silhouette is on the left).
        """
        flip_p = p if p is not None else self.params["flip_prob"]
        if random.random() > flip_p:
            return image
        return cv2.flip(image, 1)

    def add_gaussian_noise(
        self, image: np.ndarray, p: float = 0.3
    ) -> np.ndarray:
        """Add Gaussian noise to simulate imaging artifacts."""
        if random.random() > p:
            return image

        noise = np.random.normal(
            0, self.params["noise_std"] * 255, image.shape
        ).astype(np.float32)
        noisy = image.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    def elastic_transform(
        self, image: np.ndarray, p: float = 0.2
    ) -> np.ndarray:
        """
        Apply elastic deformation to simulate tissue variability.

        Commonly used in medical image augmentation to model natural
        anatomical variation.
        """
        alpha = self.params["elastic_alpha"]
        if random.random() > p or alpha == 0:
            return image

        sigma = alpha * 0.3
        h, w = image.shape[:2]

        dx = cv2.GaussianBlur(
            (np.random.rand(h, w) * 2 - 1).astype(np.float32),
            (0, 0),
            sigma,
        ) * alpha
        dy = cv2.GaussianBlur(
            (np.random.rand(h, w) * 2 - 1).astype(np.float32),
            (0, 0),
            sigma,
        ) * alpha

        x, y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)

        return cv2.remap(
            image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )

    def cutout(
        self,
        image: np.ndarray,
        num_patches: int = 1,
        patch_ratio: float = 0.1,
        p: float = 0.3,
    ) -> np.ndarray:
        """
        Apply cutout regularization by masking random patches.

        Args:
            image: Input image.
            num_patches: Number of patches to mask.
            patch_ratio: Patch size as a fraction of image dimensions.
            p: Probability of applying the augmentation.
        """
        if random.random() > p:
            return image

        result = image.copy()
        h, w = result.shape[:2]
        patch_h = int(h * patch_ratio)
        patch_w = int(w * patch_ratio)

        for _ in range(num_patches):
            cy = random.randint(0, h - 1)
            cx = random.randint(0, w - 1)
            y1 = max(0, cy - patch_h // 2)
            y2 = min(h, cy + patch_h // 2)
            x1 = max(0, cx - patch_w // 2)
            x2 = min(w, cx + patch_w // 2)
            result[y1:y2, x1:x2] = 0

        return result

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        Apply the full augmentation pipeline.

        Args:
            image: Input image as numpy array (H, W) or (H, W, C).

        Returns:
            Augmented image.
        """
        augmented = image.copy()
        augmented = self.random_rotation(augmented)
        augmented = self.random_brightness_contrast(augmented)
        augmented = self.random_scale_translate(augmented)
        augmented = self.random_horizontal_flip(augmented)
        augmented = self.add_gaussian_noise(augmented)
        augmented = self.elastic_transform(augmented)
        augmented = self.cutout(augmented)
        return augmented

    def get_torchvision_transforms(self) -> transforms.Compose:
        """Return an equivalent torchvision transform pipeline."""
        transform_list = [
            transforms.RandomRotation(degrees=self.params["rotation_range"]),
            transforms.ColorJitter(
                brightness=self.params["brightness_range"],
                contrast=self.params["contrast_range"],
            ),
            transforms.RandomAffine(
                degrees=0,
                translate=(
                    self.params["translate_range"],
                    self.params["translate_range"],
                ),
                scale=self.params["scale_range"],
            ),
            transforms.Resize(self.target_size),
            transforms.ToTensor(),
        ]

        if self.params["flip_prob"] > 0:
            transform_list.insert(
                0, transforms.RandomHorizontalFlip(p=self.params["flip_prob"])
            )

        return transforms.Compose(transform_list)
