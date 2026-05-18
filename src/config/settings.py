"""
Pydantic-based application settings.

Loads configuration from environment variables and .env files
with type validation and sensible defaults.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Application-wide configuration.

    All settings can be overridden via environment variables
    prefixed with MEDXPERT_ (e.g., MEDXPERT_DEVICE=cuda).
    """

    # Model configuration
    model_dir: Path = Field(
        default=Path("./checkpoints"),
        description="Directory containing model checkpoint files.",
    )
    default_backbone: str = Field(
        default="densenet121",
        description="Default backbone architecture for new models.",
    )
    num_classes: int = Field(
        default=3,
        ge=2,
        description="Number of classification output classes.",
    )
    image_size: int = Field(
        default=224,
        description="Input image spatial dimension (square).",
    )

    # Inference settings
    device: str = Field(
        default="cuda",
        description="Torch device for inference (cuda, cpu, mps).",
    )
    batch_size: int = Field(
        default=32,
        ge=1,
        le=256,
        description="Default batch size for inference.",
    )
    num_workers: int = Field(
        default=4,
        ge=0,
        description="Number of data loader worker processes.",
    )
    mixed_precision: bool = Field(
        default=True,
        description="Whether to use automatic mixed precision (AMP).",
    )

    # Preprocessing
    apply_clahe: bool = Field(
        default=True,
        description="Apply CLAHE contrast enhancement during preprocessing.",
    )
    clahe_clip_limit: float = Field(
        default=2.0,
        gt=0,
        description="CLAHE adaptive contrast clip limit.",
    )

    # Training
    learning_rate: float = Field(
        default=1e-4,
        gt=0,
        description="Initial learning rate for training.",
    )
    weight_decay: float = Field(
        default=1e-5,
        ge=0,
        description="L2 regularization weight decay.",
    )
    max_epochs: int = Field(
        default=50,
        ge=1,
        description="Maximum number of training epochs.",
    )
    early_stopping_patience: int = Field(
        default=10,
        ge=1,
        description="Epochs to wait before early stopping.",
    )

    # API server
    api_host: str = Field(default="0.0.0.0", description="API server host.")
    api_port: int = Field(default=8000, description="API server port.")
    cors_origins: list[str] = Field(
        default=["*"],
        description="Allowed CORS origins.",
    )
    max_upload_size_mb: int = Field(
        default=50,
        description="Maximum upload file size in megabytes.",
    )

    # Logging
    log_level: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR).",
    )
    log_format: str = Field(
        default="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        description="Python logging format string.",
    )

    # Class labels for different tasks
    covid_class_labels: list[str] = Field(
        default=["Normal", "COVID-19", "Pneumonia"],
        description="Class labels for COVID-19 detection task.",
    )
    retinopathy_class_labels: list[str] = Field(
        default=[
            "No DR",
            "Mild",
            "Moderate",
            "Severe",
            "Proliferative DR",
        ],
        description="Class labels for diabetic retinopathy grading.",
    )

    model_config = {
        "env_prefix": "MEDXPERT_",
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }

    @field_validator("device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        allowed = {"cuda", "cpu", "mps"}
        if v not in allowed:
            raise ValueError(f"Device must be one of {allowed}, got '{v}'")
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        v = v.upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v not in allowed:
            raise ValueError(f"Log level must be one of {allowed}")
        return v


class TrainingConfig(BaseSettings):
    """Training-specific configuration for a single experiment."""

    experiment_name: str = "default"
    data_dir: Path = Path("./data")
    output_dir: Path = Path("./outputs")
    backbone: str = "densenet121"
    num_classes: int = 3
    image_size: int = 224
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    max_epochs: int = 50
    early_stopping_patience: int = 10
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    mixup_alpha: float = 0.0
    freeze_backbone_epochs: int = 0
    gradient_clip_val: Optional[float] = 1.0
    seed: int = 42

    model_config = {
        "env_prefix": "MEDXPERT_TRAIN_",
        "env_file": ".env",
    }
