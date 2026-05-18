"""
Model registry for managing multiple trained models.

Provides model versioning, lazy loading, metadata tracking,
and lifecycle management for production deployments.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch

from src.models.classifier import MedicalClassifier

logger = logging.getLogger(__name__)


@dataclass
class ModelEntry:
    """Registry entry for a single model."""

    name: str
    backbone: str
    num_classes: int
    checkpoint_path: Path
    class_labels: Optional[list[str]] = None
    version: str = "1.0.0"
    description: str = ""
    created_at: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    _model: Optional[MedicalClassifier] = field(default=None, repr=False)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None


class ModelRegistry:
    """
    Centralized registry for managing trained model checkpoints.

    Supports registration, lazy loading, version tracking, and
    metadata management for multiple concurrent models.
    """

    def __init__(self) -> None:
        self._entries: dict[str, ModelEntry] = {}
        self._default_model: Optional[str] = None

    def register(
        self,
        name: str,
        backbone: str,
        num_classes: int,
        checkpoint_path: str | Path,
        class_labels: Optional[list[str]] = None,
        version: str = "1.0.0",
        description: str = "",
        metrics: Optional[dict[str, float]] = None,
        set_default: bool = False,
    ) -> None:
        """
        Register a model in the registry.

        Args:
            name: Unique model identifier.
            backbone: Architecture name.
            num_classes: Number of output classes.
            checkpoint_path: Path to the checkpoint file.
            class_labels: Optional list of human-readable class names.
            version: Semantic version string.
            description: Human-readable description.
            metrics: Validation metrics dictionary.
            set_default: Whether to set this as the default model.
        """
        path = Path(checkpoint_path)
        if not path.exists():
            logger.warning("Checkpoint not found at %s (will fail on load).", path)

        entry = ModelEntry(
            name=name,
            backbone=backbone,
            num_classes=num_classes,
            checkpoint_path=path,
            class_labels=class_labels,
            version=version,
            description=description,
            created_at=datetime.now().isoformat(),
            metrics=metrics or {},
        )

        self._entries[name] = entry
        if set_default or self._default_model is None:
            self._default_model = name

        logger.info("Registered model: %s (v%s, %s)", name, version, backbone)

    def get_model(self, name: Optional[str] = None) -> Optional[MedicalClassifier]:
        """
        Get a loaded model by name, loading it lazily if needed.

        Args:
            name: Model name. If None or 'default', returns the default model.

        Returns:
            The loaded MedicalClassifier, or None if not found.
        """
        if name is None or name == "default":
            name = self._default_model
        if name is None or name not in self._entries:
            return None

        entry = self._entries[name]
        if not entry.is_loaded:
            self._load_model(entry)

        return entry._model

    def _load_model(self, entry: ModelEntry) -> None:
        """Load a model checkpoint into memory."""
        logger.info("Loading model: %s from %s", entry.name, entry.checkpoint_path)

        model = MedicalClassifier(
            backbone=entry.backbone,
            num_classes=entry.num_classes,
            pretrained=False,
        )

        if entry.checkpoint_path.exists():
            model.load_weights(entry.checkpoint_path)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        entry._model = model

        logger.info(
            "Model '%s' loaded (%d params, device=%s)",
            entry.name,
            model.num_parameters,
            device,
        )

    def unload(self, name: str) -> None:
        """Unload a model from memory."""
        if name in self._entries:
            self._entries[name]._model = None
            logger.info("Unloaded model: %s", name)

    def unload_all(self) -> None:
        """Unload all models from memory."""
        for entry in self._entries.values():
            entry._model = None
        logger.info("Unloaded all models.")

    def list_models(self) -> list[str]:
        """Return names of all registered models."""
        return list(self._entries.keys())

    def get_model_info(self, name: str) -> Optional[dict[str, Any]]:
        """Get detailed information about a registered model."""
        if name not in self._entries:
            return None
        entry = self._entries[name]
        return {
            "name": entry.name,
            "backbone": entry.backbone,
            "num_classes": entry.num_classes,
            "version": entry.version,
            "description": entry.description,
            "created_at": entry.created_at,
            "metrics": entry.metrics,
            "is_loaded": entry.is_loaded,
            "checkpoint_path": str(entry.checkpoint_path),
            "class_labels": entry.class_labels,
        }

    def get_class_labels(self, name: str) -> Optional[list[str]]:
        """Get class labels for a registered model."""
        if name not in self._entries:
            return None
        return self._entries[name].class_labels

    def load_from_directory(self, model_dir: str | Path) -> int:
        """
        Auto-discover and register models from a directory.

        Expects each model to have a companion .json metadata file
        with the same stem as the .pth checkpoint.

        Args:
            model_dir: Directory to scan for checkpoints.

        Returns:
            Number of models registered.
        """
        model_dir = Path(model_dir)
        if not model_dir.exists():
            logger.warning("Model directory does not exist: %s", model_dir)
            return 0

        count = 0
        for checkpoint_path in sorted(model_dir.glob("*.pth")):
            meta_path = checkpoint_path.with_suffix(".json")
            if meta_path.exists():
                try:
                    with open(meta_path) as f:
                        meta = json.load(f)
                    self.register(
                        name=meta.get("name", checkpoint_path.stem),
                        backbone=meta.get("backbone", "densenet121"),
                        num_classes=meta.get("num_classes", 3),
                        checkpoint_path=checkpoint_path,
                        class_labels=meta.get("class_labels"),
                        version=meta.get("version", "1.0.0"),
                        description=meta.get("description", ""),
                        metrics=meta.get("metrics", {}),
                    )
                    count += 1
                except Exception as exc:
                    logger.warning("Failed to load metadata %s: %s", meta_path, exc)
            else:
                # Register with defaults
                self.register(
                    name=checkpoint_path.stem,
                    backbone="densenet121",
                    num_classes=3,
                    checkpoint_path=checkpoint_path,
                )
                count += 1

        logger.info("Auto-registered %d models from %s", count, model_dir)
        return count

    def save_registry(self, path: str | Path) -> None:
        """Save the registry state to a JSON file."""
        path = Path(path)
        data = {}
        for name, entry in self._entries.items():
            data[name] = {
                "name": entry.name,
                "backbone": entry.backbone,
                "num_classes": entry.num_classes,
                "checkpoint_path": str(entry.checkpoint_path),
                "class_labels": entry.class_labels,
                "version": entry.version,
                "description": entry.description,
                "created_at": entry.created_at,
                "metrics": entry.metrics,
            }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info("Saved registry to %s", path)
