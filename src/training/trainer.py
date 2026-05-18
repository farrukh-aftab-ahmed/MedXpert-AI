"""Training loop with early stopping, checkpointing, and metrics logging."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.training.metrics import build_report, ClassificationReport

logger = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-2
    patience: int = 10
    checkpoint_dir: str = "checkpoints"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    mixed_precision: bool = True
    gradient_clip: float = 1.0
    class_names: list[str] = field(default_factory=list)


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score: float | None = None

    def should_stop(self, val_loss: float) -> bool:
        if self.best_score is None or val_loss < self.best_score - self.min_delta:
            self.best_score = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


class Trainer:
    def __init__(self, model: nn.Module, config: TrainerConfig | None = None):
        self.config = config or TrainerConfig()
        self.model = model.to(self.config.device)
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.config.epochs)
        self.criterion = nn.CrossEntropyLoss()
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.config.mixed_precision)
        self.early_stopping = EarlyStopping(patience=self.config.patience)
        self.checkpoint_dir = Path(self.config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict[str, Any]] = []

    def _train_epoch(self, loader: DataLoader) -> tuple[float, float]:
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images = images.to(self.config.device)
            labels = labels.to(self.config.device)
            self.optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=self.config.mixed_precision):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
        return total_loss / total, correct / total

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> tuple[float, ClassificationReport]:
        self.model.eval()
        total_loss, all_preds, all_labels, all_probs = 0.0, [], [], []
        total = 0
        for images, labels in loader:
            images = images.to(self.config.device)
            labels = labels.to(self.config.device)
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            total += images.size(0)
            probs = torch.softmax(outputs, dim=1)
            all_preds.append(outputs.argmax(1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_labels)
        y_probs = np.concatenate(all_probs)
        report = build_report(y_true, y_pred, y_probs, self.config.class_names or None)
        return total_loss / total, report

    def _save_checkpoint(self, epoch: int, val_loss: float):
        path = self.checkpoint_dir / f"best_model.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_loss": val_loss,
            },
            path,
        )
        logger.info(f"Checkpoint saved: epoch {epoch}, val_loss={val_loss:.4f}")

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> list[dict[str, Any]]:
        logger.info(f"Training on {self.config.device} for up to {self.config.epochs} epochs")
        best_val_loss = float("inf")

        for epoch in range(1, self.config.epochs + 1):
            t0 = time.time()
            train_loss, train_acc = self._train_epoch(train_loader)
            val_loss, report = self._validate(val_loader)
            self.scheduler.step()
            elapsed = time.time() - t0

            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": report.accuracy,
                "val_kappa": report.cohens_kappa,
                "val_mean_auc": float(report.auc_per_class.mean()),
                "elapsed": elapsed,
            }
            self.history.append(record)
            logger.info(
                f"Epoch {epoch}/{self.config.epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={report.accuracy:.4f} "
                f"kappa={report.cohens_kappa:.4f} | {elapsed:.1f}s"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self._save_checkpoint(epoch, val_loss)

            if self.early_stopping.should_stop(val_loss):
                logger.info(f"Early stopping at epoch {epoch}")
                break

        return self.history
