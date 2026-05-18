"""
Grad-CAM and attention-based explainability for medical image classifiers.

Provides clinically interpretable visualizations that highlight regions
of diagnostic relevance in chest X-rays and retinal fundus images.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from src.models.classifier import MedicalClassifier

logger = logging.getLogger(__name__)


class GradCAMExplainer:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).

    Generates saliency heatmaps that indicate which spatial regions of the
    input image most influenced the model's prediction. Essential for
    clinical trust and regulatory compliance.

    Args:
        model: A trained MedicalClassifier instance.
        target_layer: Name of the convolutional layer to hook for gradients.
                      If None, the last convolutional layer is used automatically.
    """

    def __init__(
        self,
        model: MedicalClassifier,
        target_layer: Optional[str] = None,
    ) -> None:
        self.model = model
        self.model.eval()

        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None

        self._target_layer = self._resolve_target_layer(target_layer)
        self._register_hooks()

    def _resolve_target_layer(self, layer_name: Optional[str]) -> torch.nn.Module:
        """Resolve the target layer by name or pick the last conv layer."""
        if layer_name is not None:
            parts = layer_name.split(".")
            module = self.model
            for part in parts:
                module = getattr(module, part)
            return module

        # Auto-detect last convolutional layer in features
        last_conv = None
        for module in self.model.features.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.BatchNorm2d)):
                last_conv = module
        if last_conv is None:
            raise ValueError(
                "Could not auto-detect target layer. Please specify one."
            )
        return last_conv

    def _register_hooks(self) -> None:
        """Register forward and backward hooks on the target layer."""

        def forward_hook(
            module: torch.nn.Module,
            input: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            self._activations = output.detach()

        def backward_hook(
            module: torch.nn.Module,
            grad_input: tuple[torch.Tensor, ...],
            grad_output: tuple[torch.Tensor, ...],
        ) -> None:
            self._gradients = grad_output[0].detach()

        self._forward_handle = self._target_layer.register_forward_hook(forward_hook)
        self._backward_handle = self._target_layer.register_full_backward_hook(
            backward_hook
        )

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_index: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap for the given input.

        Args:
            input_tensor: Preprocessed image tensor of shape (1, C, H, W) or (C, H, W).
            class_index: Target class index. If None, uses the predicted class.

        Returns:
            Heatmap as a numpy array of shape (H, W) with values in [0, 1].
        """
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)

        input_tensor = input_tensor.requires_grad_(True)
        device = next(self.model.parameters()).device
        input_tensor = input_tensor.to(device)

        # Forward pass
        output = self.model(input_tensor)

        if class_index is None:
            class_index = output.argmax(dim=1).item()

        # Backward pass for target class
        self.model.zero_grad()
        target = output[0, class_index]
        target.backward()

        if self._gradients is None or self._activations is None:
            raise RuntimeError("Hooks did not capture gradients or activations.")

        # Compute Grad-CAM
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)

        # Upsample to input resolution
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    def generate_multi_class(
        self,
        input_tensor: torch.Tensor,
        class_indices: list[int],
    ) -> dict[int, np.ndarray]:
        """Generate Grad-CAM heatmaps for multiple target classes."""
        return {
            idx: self.generate(input_tensor, class_index=idx)
            for idx in class_indices
        }

    @staticmethod
    def apply_colormap(heatmap: np.ndarray, colormap: str = "jet") -> np.ndarray:
        """
        Apply a matplotlib colormap to a grayscale heatmap.

        Args:
            heatmap: Array of shape (H, W) with values in [0, 1].
            colormap: Matplotlib colormap name.

        Returns:
            RGB array of shape (H, W, 3) with values in [0, 255].
        """
        import matplotlib.cm as cm

        cmap = cm.get_cmap(colormap)
        colored = cmap(heatmap)[:, :, :3]  # Drop alpha channel
        return (colored * 255).astype(np.uint8)

    @staticmethod
    def create_overlay(
        original: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
        colormap: str = "jet",
    ) -> np.ndarray:
        """
        Overlay a Grad-CAM heatmap on the original image.

        Args:
            original: Original image as numpy array (H, W, 3) in [0, 255].
            heatmap: Grad-CAM heatmap (H, W) in [0, 1].
            alpha: Blending factor for the heatmap overlay.
            colormap: Matplotlib colormap name.

        Returns:
            Blended image as numpy array (H, W, 3) in [0, 255].
        """
        from PIL import Image

        colored_heatmap = GradCAMExplainer.apply_colormap(heatmap, colormap)

        # Resize heatmap to match original if needed
        if colored_heatmap.shape[:2] != original.shape[:2]:
            hm_img = Image.fromarray(colored_heatmap)
            hm_img = hm_img.resize(
                (original.shape[1], original.shape[0]), Image.BILINEAR
            )
            colored_heatmap = np.array(hm_img)

        overlay = (
            (1 - alpha) * original.astype(np.float32)
            + alpha * colored_heatmap.astype(np.float32)
        )
        return np.clip(overlay, 0, 255).astype(np.uint8)

    def save_overlay(
        self,
        input_tensor: torch.Tensor,
        heatmap: np.ndarray,
        output_path: str | Path,
        alpha: float = 0.4,
    ) -> Path:
        """
        Save a Grad-CAM overlay image to disk.

        Args:
            input_tensor: Original image tensor (1, C, H, W) or (C, H, W).
            heatmap: Grad-CAM heatmap from generate().
            output_path: File path for the output image.
            alpha: Heatmap overlay transparency.

        Returns:
            Path to the saved image.
        """
        from PIL import Image

        if input_tensor.dim() == 4:
            input_tensor = input_tensor.squeeze(0)

        # Convert tensor to numpy image (C, H, W) -> (H, W, C)
        img = input_tensor.detach().cpu().numpy().transpose(1, 2, 0)
        img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(
            np.uint8
        )

        # Handle grayscale inputs
        if img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)

        overlay = self.create_overlay(img, heatmap, alpha=alpha)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(output_path)
        logger.info("Saved Grad-CAM overlay to %s", output_path)
        return output_path

    def cleanup(self) -> None:
        """Remove registered hooks."""
        self._forward_handle.remove()
        self._backward_handle.remove()

    def __del__(self) -> None:
        try:
            self.cleanup()
        except Exception:
            pass


class AttentionMapExtractor:
    """
    Extract and visualize self-attention maps from Vision Transformer layers.

    Useful for understanding spatial attention patterns in ViT-based
    medical image classifiers.
    """

    def __init__(self, model: torch.nn.Module, layer_index: int = -1) -> None:
        self.model = model
        self.layer_index = layer_index
        self._attention_maps: list[torch.Tensor] = []

    def extract(self, input_tensor: torch.Tensor) -> np.ndarray:
        """
        Extract attention maps from the specified transformer layer.

        Args:
            input_tensor: Input tensor of shape (1, C, H, W).

        Returns:
            Attention map as numpy array.
        """
        hooks = []

        def hook_fn(
            module: torch.nn.Module,
            input: tuple,
            output: tuple,
        ) -> None:
            if isinstance(output, tuple) and len(output) >= 2:
                self._attention_maps.append(output[1].detach())

        # Register hooks on all attention layers
        for name, module in self.model.named_modules():
            if "attn" in name.lower() or "attention" in name.lower():
                handle = module.register_forward_hook(hook_fn)
                hooks.append(handle)

        # Forward pass
        self.model.eval()
        with torch.no_grad():
            self.model(input_tensor)

        # Cleanup
        for h in hooks:
            h.remove()

        if not self._attention_maps:
            raise RuntimeError("No attention maps captured. Model may not be a ViT.")

        attn = self._attention_maps[self.layer_index]
        # Average over heads: (batch, heads, seq, seq) -> (batch, seq, seq)
        attn_avg = attn.mean(dim=1).squeeze(0).cpu().numpy()
        self._attention_maps.clear()
        return attn_avg
