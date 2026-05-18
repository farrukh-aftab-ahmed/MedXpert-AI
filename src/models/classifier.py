"""
Multi-backbone medical image classifier.

Supports ResNet-50, DenseNet-121, and EfficientNet-B4 backbones with
configurable classification heads for chest X-ray pathology detection
and diabetic retinopathy grading.
"""

from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

logger = logging.getLogger(__name__)


class BackboneType(str, Enum):
    """Supported backbone architectures."""

    RESNET50 = "resnet50"
    DENSENET121 = "densenet121"
    EFFICIENTNET_B4 = "efficientnet_b4"


class ClassificationHead(nn.Module):
    """Configurable classification head with dropout and optional hidden layers."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dim: int = 512,
        dropout_rate: float = 0.3,
        use_hidden_layer: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []

        if use_hidden_layer:
            layers.extend([
                nn.Linear(in_features, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout_rate),
                nn.Linear(hidden_dim, num_classes),
            ])
        else:
            layers.extend([
                nn.Dropout(p=dropout_rate),
                nn.Linear(in_features, num_classes),
            ])

        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class MedicalClassifier(nn.Module):
    """
    Medical image classifier with interchangeable backbones.

    Supports transfer learning from ImageNet-pretrained weights with
    a custom classification head designed for medical imaging tasks.

    Args:
        backbone: Architecture name (resnet50, densenet121, efficientnet_b4).
        num_classes: Number of output classes.
        pretrained: Whether to load ImageNet-pretrained weights.
        dropout_rate: Dropout probability in the classification head.
        freeze_backbone: If True, freeze backbone parameters for feature extraction.
        hidden_dim: Hidden layer dimension in the classification head.
    """

    def __init__(
        self,
        backbone: str = "densenet121",
        num_classes: int = 3,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        freeze_backbone: bool = False,
        hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.backbone_name = BackboneType(backbone)
        self.num_classes = num_classes

        self.features, in_features = self._build_backbone(pretrained)
        self.classifier = ClassificationHead(
            in_features=in_features,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
        )

        if freeze_backbone:
            self._freeze_backbone()

        logger.info(
            "Initialized %s classifier with %d classes (pretrained=%s)",
            self.backbone_name.value,
            num_classes,
            pretrained,
        )

    def _build_backbone(self, pretrained: bool) -> tuple[nn.Module, int]:
        """Construct the backbone feature extractor."""
        weights = "IMAGENET1K_V1" if pretrained else None

        if self.backbone_name == BackboneType.RESNET50:
            base = models.resnet50(weights=weights)
            in_features = base.fc.in_features
            # Remove the original fully connected layer
            features = nn.Sequential(*list(base.children())[:-1], nn.Flatten())
            return features, in_features

        if self.backbone_name == BackboneType.DENSENET121:
            base = models.densenet121(weights=weights)
            in_features = base.classifier.in_features
            features = base.features
            return features, in_features

        if self.backbone_name == BackboneType.EFFICIENTNET_B4:
            base = models.efficientnet_b4(weights=weights)
            in_features = base.classifier[1].in_features
            features = base.features
            return features, in_features

        raise ValueError(f"Unsupported backbone: {self.backbone_name}")

    def _freeze_backbone(self) -> None:
        """Freeze all backbone parameters."""
        for param in self.features.parameters():
            param.requires_grad = False
        logger.info("Backbone parameters frozen for feature extraction mode.")

    def unfreeze_backbone(self, from_layer: Optional[int] = None) -> None:
        """
        Unfreeze backbone parameters for fine-tuning.

        Args:
            from_layer: If specified, only unfreeze layers from this index onward.
        """
        params = list(self.features.parameters())
        start = from_layer if from_layer is not None else 0
        for param in params[start:]:
            param.requires_grad = True
        count = len(params) - start
        logger.info("Unfroze %d backbone parameters (from layer %d).", count, start)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature embeddings before the classification head."""
        features = self.features(x)
        if self.backbone_name in (BackboneType.DENSENET121, BackboneType.EFFICIENTNET_B4):
            features = F.adaptive_avg_pool2d(features, (1, 1))
            features = torch.flatten(features, 1)
        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through backbone and classification head.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Logits tensor of shape (B, num_classes).
        """
        features = self.extract_features(x)
        logits = self.classifier(features)
        return logits

    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Run inference and return class probabilities and predicted labels.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Dictionary with 'probabilities', 'predicted_class', and 'confidence'.
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            confidence, predicted_class = torch.max(probabilities, dim=1)

        return {
            "probabilities": probabilities,
            "predicted_class": predicted_class,
            "confidence": confidence,
        }

    def load_weights(self, path: str | Path) -> None:
        """Load model weights from a checkpoint file."""
        checkpoint_path = Path(path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.load_state_dict(state_dict, strict=False)
        logger.info("Loaded weights from %s", checkpoint_path)

    def save_weights(self, path: str | Path, metadata: Optional[dict] = None) -> None:
        """Save model weights with optional metadata."""
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        payload: dict = {
            "model_state_dict": self.state_dict(),
            "backbone": self.backbone_name.value,
            "num_classes": self.num_classes,
        }
        if metadata:
            payload["metadata"] = metadata

        torch.save(payload, checkpoint_path)
        logger.info("Saved weights to %s", checkpoint_path)

    @property
    def num_parameters(self) -> int:
        """Total number of model parameters."""
        return sum(p.numel() for p in self.parameters())

    @property
    def num_trainable_parameters(self) -> int:
        """Number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
