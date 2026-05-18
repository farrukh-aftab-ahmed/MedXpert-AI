"""
Medical image preprocessing pipeline.

Implements CLAHE contrast enhancement, intensity normalization, histogram
equalization, and resizing tailored for chest X-ray and retinal fundus images.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torchvision import transforms

logger = logging.getLogger(__name__)


class MedicalImagePreprocessor:
    """
    Preprocessing pipeline for medical images.

    Applies a configurable chain of operations: loading, resizing,
    CLAHE enhancement, histogram equalization, intensity normalization,
    and conversion to PyTorch tensors.

    Args:
        target_size: Output spatial dimensions (H, W).
        apply_clahe: Whether to apply CLAHE contrast enhancement.
        clahe_clip_limit: CLAHE clip limit for adaptive contrast.
        clahe_grid_size: CLAHE tile grid size.
        normalize: Whether to apply ImageNet normalization.
        grayscale: Whether to convert images to single-channel grayscale.
        histogram_equalization: Whether to apply global histogram equalization.
    """

    # ImageNet normalization statistics
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    # Chest X-ray specific normalization (computed from large CXR datasets)
    CXR_MEAN = [0.4984]
    CXR_STD = [0.2483]

    def __init__(
        self,
        target_size: tuple[int, int] = (224, 224),
        apply_clahe: bool = True,
        clahe_clip_limit: float = 2.0,
        clahe_grid_size: tuple[int, int] = (8, 8),
        normalize: bool = True,
        grayscale: bool = False,
        histogram_equalization: bool = False,
    ) -> None:
        self.target_size = target_size
        self.apply_clahe = apply_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_grid_size = clahe_grid_size
        self.normalize = normalize
        self.grayscale = grayscale
        self.histogram_equalization = histogram_equalization

        if apply_clahe:
            self._clahe = cv2.createCLAHE(
                clipLimit=clahe_clip_limit,
                tileGridSize=clahe_grid_size,
            )

        self._build_transform()

    def _build_transform(self) -> None:
        """Construct the torchvision transform chain."""
        transform_list: list = [
            transforms.ToPILImage(),
            transforms.Resize(self.target_size),
            transforms.ToTensor(),
        ]

        if self.normalize:
            if self.grayscale:
                transform_list.append(
                    transforms.Normalize(mean=self.CXR_MEAN, std=self.CXR_STD)
                )
            else:
                transform_list.append(
                    transforms.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD)
                )

        self.transform = transforms.Compose(transform_list)

    def load_image(self, path: str | Path) -> np.ndarray:
        """
        Load an image from disk.

        Args:
            path: Path to the image file (PNG, JPEG, TIFF, BMP).

        Returns:
            Image as a numpy array in BGR format (OpenCV default).
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Failed to decode image: {path}")

        return image

    def apply_clahe_enhancement(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

        Enhances local contrast in medical images, particularly useful
        for revealing subtle pathological features in chest X-rays.

        Args:
            image: Input image as numpy array.

        Returns:
            CLAHE-enhanced image.
        """
        if len(image.shape) == 2:
            return self._clahe.apply(image)

        if image.shape[2] == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        return self._clahe.apply(image[:, :, 0])

    def apply_histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """Apply global histogram equalization."""
        if len(image.shape) == 2:
            return cv2.equalizeHist(image)

        if image.shape[2] == 3:
            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

        return cv2.equalizeHist(image[:, :, 0])

    def remove_borders(
        self, image: np.ndarray, threshold: int = 10
    ) -> np.ndarray:
        """
        Remove black borders commonly found in X-ray images.

        Args:
            image: Input image.
            threshold: Pixel intensity threshold for border detection.

        Returns:
            Cropped image with borders removed.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        mask = gray > threshold
        coords = np.argwhere(mask)

        if coords.size == 0:
            return image

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        if len(image.shape) == 3:
            return image[y_min : y_max + 1, x_min : x_max + 1, :]
        return image[y_min : y_max + 1, x_min : x_max + 1]

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Apply the full preprocessing pipeline to a numpy image.

        Args:
            image: Raw image as numpy array.

        Returns:
            Preprocessed image as a PyTorch tensor.
        """
        processed = image.copy()

        # Convert to grayscale if needed
        if self.grayscale and len(processed.shape) == 3 and processed.shape[2] == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

        # Apply CLAHE
        if self.apply_clahe:
            processed = self.apply_clahe_enhancement(processed)

        # Apply histogram equalization
        if self.histogram_equalization:
            processed = self.apply_histogram_equalization(processed)

        # Ensure 3-channel for torchvision transforms (unless grayscale)
        if not self.grayscale and len(processed.shape) == 2:
            processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

        # Convert BGR to RGB for torchvision
        if len(processed.shape) == 3 and processed.shape[2] == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)

        tensor = self.transform(processed)
        return tensor

    def load_and_preprocess(self, path: str | Path) -> torch.Tensor:
        """
        Load an image from disk and apply the full preprocessing pipeline.

        Args:
            path: Path to the image file.

        Returns:
            Preprocessed image tensor with batch dimension (1, C, H, W).
        """
        image = self.load_image(path)
        tensor = self.preprocess(image)
        return tensor.unsqueeze(0)

    def batch_preprocess(self, paths: list[str | Path]) -> torch.Tensor:
        """
        Preprocess a batch of images.

        Args:
            paths: List of image file paths.

        Returns:
            Batched tensor of shape (N, C, H, W).
        """
        tensors = [self.load_and_preprocess(p).squeeze(0) for p in paths]
        return torch.stack(tensors, dim=0)


def windowing(
    image: np.ndarray,
    window_center: float,
    window_width: float,
) -> np.ndarray:
    """
    Apply radiological windowing (brightness/contrast adjustment).

    Standard technique for viewing CT and X-ray images at different
    tissue density windows.

    Args:
        image: Input image as float array.
        window_center: Center of the intensity window (HU for CT).
        window_width: Width of the intensity window.

    Returns:
        Windowed image with values scaled to [0, 255].
    """
    lower = window_center - window_width / 2
    upper = window_center + window_width / 2
    windowed = np.clip(image, lower, upper)
    windowed = ((windowed - lower) / (upper - lower) * 255).astype(np.uint8)
    return windowed
