"""
Voting-based ensemble model selection for medical image classification.

Implements soft voting, weighted voting, and stacking ensemble strategies
inspired by published research on optimal classifier combination for
diabetic retinopathy grading and chest X-ray pathology detection.
"""

from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.classifier import MedicalClassifier

logger = logging.getLogger(__name__)


class EnsembleStrategy(str, Enum):
    """Supported ensemble combination strategies."""

    HARD_VOTE = "hard_vote"
    SOFT_VOTE = "soft_vote"
    WEIGHTED_VOTE = "weighted_vote"
    STACKING = "stacking"


class EnsembleClassifier(nn.Module):
    """
    Voting-based ensemble classifier combining multiple backbone models.

    Supports hard voting, soft voting, weighted voting, and stacking
    strategies for combining predictions from heterogeneous classifiers.
    Weighted voting assigns learned or fixed confidence weights to each
    model based on validation performance.

    Args:
        model_configs: List of dicts with 'backbone', 'weights', and optional
                       'weight' (voting weight) keys.
        strategy: Ensemble combination strategy.
        num_classes: Number of output classes.
        device: Torch device for inference.
    """

    def __init__(
        self,
        model_configs: list[dict],
        strategy: str = "weighted_vote",
        num_classes: int = 3,
        device: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.strategy = EnsembleStrategy(strategy)
        self.num_classes = num_classes
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.models = nn.ModuleList()
        self.model_weights: list[float] = []

        for config in model_configs:
            model = MedicalClassifier(
                backbone=config["backbone"],
                num_classes=num_classes,
                pretrained=False,
            )
            if "weights" in config:
                model.load_weights(config["weights"])
            model.eval()
            self.models.append(model)
            self.model_weights.append(config.get("weight", 1.0))

        # Normalize weights
        total = sum(self.model_weights)
        self.model_weights = [w / total for w in self.model_weights]

        # Stacking meta-learner
        if self.strategy == EnsembleStrategy.STACKING:
            stacking_input_dim = num_classes * len(self.models)
            self.meta_learner = nn.Sequential(
                nn.Linear(stacking_input_dim, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(128, num_classes),
            )

        self.to(self.device)
        logger.info(
            "Initialized ensemble with %d models, strategy=%s",
            len(self.models),
            self.strategy.value,
        )

    def _collect_predictions(
        self, x: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Gather logits and probabilities from all constituent models."""
        all_logits: list[torch.Tensor] = []
        all_probs: list[torch.Tensor] = []

        for model in self.models:
            with torch.no_grad():
                logits = model(x)
                probs = F.softmax(logits, dim=1)
                all_logits.append(logits)
                all_probs.append(probs)

        return all_logits, all_probs

    def _hard_vote(self, all_probs: list[torch.Tensor]) -> torch.Tensor:
        """Majority voting on predicted classes."""
        votes = torch.stack(
            [probs.argmax(dim=1) for probs in all_probs], dim=0
        )  # (num_models, batch)

        batch_size = votes.shape[1]
        result = torch.zeros(batch_size, self.num_classes, device=self.device)

        for i in range(batch_size):
            for vote in votes[:, i]:
                result[i, vote.item()] += 1.0

        return result / len(self.models)

    def _soft_vote(self, all_probs: list[torch.Tensor]) -> torch.Tensor:
        """Average probabilities across all models."""
        stacked = torch.stack(all_probs, dim=0)  # (num_models, batch, classes)
        return stacked.mean(dim=0)

    def _weighted_vote(self, all_probs: list[torch.Tensor]) -> torch.Tensor:
        """Weighted average of probabilities using model confidence weights."""
        weights = torch.tensor(
            self.model_weights, dtype=torch.float32, device=self.device
        )
        stacked = torch.stack(all_probs, dim=0)  # (num_models, batch, classes)
        weighted = stacked * weights.view(-1, 1, 1)
        return weighted.sum(dim=0)

    def _stacking(self, all_probs: list[torch.Tensor]) -> torch.Tensor:
        """Stacking: feed concatenated probabilities through a meta-learner."""
        concatenated = torch.cat(all_probs, dim=1)  # (batch, num_models * classes)
        return self.meta_learner(concatenated)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the ensemble.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Aggregated predictions of shape (B, num_classes).
        """
        x = x.to(self.device)
        _, all_probs = self._collect_predictions(x)

        strategy_map = {
            EnsembleStrategy.HARD_VOTE: self._hard_vote,
            EnsembleStrategy.SOFT_VOTE: self._soft_vote,
            EnsembleStrategy.WEIGHTED_VOTE: self._weighted_vote,
            EnsembleStrategy.STACKING: self._stacking,
        }

        combine_fn = strategy_map[self.strategy]
        return combine_fn(all_probs)

    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Run ensemble inference with detailed output.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Dictionary with aggregated probabilities, predicted class,
            confidence, and per-model predictions.
        """
        self.eval()
        x = x.to(self.device)

        _, all_probs = self._collect_predictions(x)
        aggregated = self.forward(x)

        if self.strategy == EnsembleStrategy.STACKING:
            aggregated = F.softmax(aggregated, dim=1)

        confidence, predicted_class = torch.max(aggregated, dim=1)

        per_model = [
            {
                "probabilities": probs,
                "predicted_class": probs.argmax(dim=1),
            }
            for probs in all_probs
        ]

        agreement = self._compute_agreement(all_probs)

        return {
            "probabilities": aggregated,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "per_model_predictions": per_model,
            "model_agreement": agreement,
        }

    def _compute_agreement(self, all_probs: list[torch.Tensor]) -> torch.Tensor:
        """Compute the fraction of models that agree on the predicted class."""
        predictions = torch.stack(
            [probs.argmax(dim=1) for probs in all_probs], dim=0
        )
        mode_pred = predictions.mode(dim=0).values  # (batch,)
        agreement = (predictions == mode_pred.unsqueeze(0)).float().mean(dim=0)
        return agreement

    def update_weights(self, new_weights: list[float]) -> None:
        """Update model voting weights (e.g., based on validation performance)."""
        if len(new_weights) != len(self.models):
            raise ValueError(
                f"Expected {len(self.models)} weights, got {len(new_weights)}"
            )
        total = sum(new_weights)
        self.model_weights = [w / total for w in new_weights]
        logger.info("Updated ensemble weights: %s", self.model_weights)

    def get_model_contributions(
        self, x: torch.Tensor
    ) -> list[dict[str, torch.Tensor]]:
        """
        Analyze individual model contributions to the ensemble decision.

        Returns per-model predictions alongside their voting weights.
        """
        x = x.to(self.device)
        _, all_probs = self._collect_predictions(x)

        contributions = []
        for i, probs in enumerate(all_probs):
            confidence, pred_class = torch.max(probs, dim=1)
            contributions.append({
                "model_index": i,
                "backbone": self.models[i].backbone_name.value,
                "weight": self.model_weights[i],
                "predicted_class": pred_class,
                "confidence": confidence,
                "probabilities": probs,
            })

        return contributions
