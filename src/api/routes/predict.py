"""
Prediction endpoints for single-image and batch inference.
"""

from __future__ import annotations

import io
import logging
import time
from typing import Optional

import numpy as np
import torch
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

from src.data.preprocessing import MedicalImagePreprocessor

logger = logging.getLogger(__name__)
router = APIRouter()

preprocessor = MedicalImagePreprocessor(target_size=(224, 224), apply_clahe=True)


class PredictionResult(BaseModel):
    """Schema for a single prediction result."""

    model_name: str
    predicted_class: int
    confidence: float
    probabilities: list[float]
    inference_time_ms: float
    class_labels: Optional[list[str]] = None


class BatchPredictionResult(BaseModel):
    """Schema for batch prediction results."""

    model_name: str
    results: list[PredictionResult]
    total_inference_time_ms: float
    batch_size: int


def _load_image_from_upload(file_bytes: bytes) -> np.ndarray:
    """Convert uploaded file bytes to a numpy image array."""
    import cv2

    nparr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode uploaded image.")
    return image


@router.post("/predict", response_model=PredictionResult)
async def predict_single(
    request: Request,
    file: UploadFile = File(..., description="Medical image file (PNG, JPEG, DICOM)"),
    model_name: str = Form(
        default="default",
        description="Name of the registered model to use for inference.",
    ),
) -> PredictionResult:
    """
    Run single-image classification inference.

    Accepts a medical image and returns the predicted class,
    confidence score, and per-class probabilities.
    """
    registry = request.app.state.model_registry
    device = request.app.state.device

    # Validate model exists
    model = registry.get_model(model_name)
    if model is None:
        available = registry.list_models()
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found. Available: {available}",
        )

    # Read and preprocess image
    try:
        contents = await file.read()
        image = _load_image_from_upload(contents)
        tensor = preprocessor.preprocess(image).unsqueeze(0).to(device)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Image preprocessing failed: {exc}",
        )

    # Run inference
    start_time = time.perf_counter()
    model.eval()
    with torch.no_grad():
        result = model.predict(tensor)
    elapsed_ms = (time.perf_counter() - start_time) * 1000

    probs = result["probabilities"].squeeze().cpu().tolist()
    pred_class = result["predicted_class"].item()
    confidence = result["confidence"].item()

    # Get class labels from model metadata if available
    class_labels = registry.get_class_labels(model_name)

    logger.info(
        "Prediction: model=%s class=%d conf=%.4f time=%.1fms",
        model_name,
        pred_class,
        confidence,
        elapsed_ms,
    )

    return PredictionResult(
        model_name=model_name,
        predicted_class=pred_class,
        confidence=round(confidence, 4),
        probabilities=[round(p, 4) for p in probs],
        inference_time_ms=round(elapsed_ms, 2),
        class_labels=class_labels,
    )


@router.post("/predict/batch", response_model=BatchPredictionResult)
async def predict_batch(
    request: Request,
    files: list[UploadFile] = File(
        ..., description="Multiple medical image files for batch inference."
    ),
    model_name: str = Form(default="default"),
) -> BatchPredictionResult:
    """
    Run batch classification inference on multiple images.

    Processes images in a single forward pass for efficiency.
    """
    registry = request.app.state.model_registry
    device = request.app.state.device

    model = registry.get_model(model_name)
    if model is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found.",
        )

    if len(files) > 64:
        raise HTTPException(
            status_code=400,
            detail="Batch size exceeds maximum of 64 images.",
        )

    # Preprocess all images
    tensors: list[torch.Tensor] = []
    for f in files:
        try:
            contents = await f.read()
            image = _load_image_from_upload(contents)
            tensor = preprocessor.preprocess(image)
            tensors.append(tensor)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to process {f.filename}: {exc}",
            )

    batch = torch.stack(tensors, dim=0).to(device)

    # Batch inference
    start_time = time.perf_counter()
    model.eval()
    with torch.no_grad():
        result = model.predict(batch)
    elapsed_ms = (time.perf_counter() - start_time) * 1000

    class_labels = registry.get_class_labels(model_name)

    results = []
    for i in range(len(files)):
        probs = result["probabilities"][i].cpu().tolist()
        results.append(
            PredictionResult(
                model_name=model_name,
                predicted_class=result["predicted_class"][i].item(),
                confidence=round(result["confidence"][i].item(), 4),
                probabilities=[round(p, 4) for p in probs],
                inference_time_ms=round(elapsed_ms / len(files), 2),
                class_labels=class_labels,
            )
        )

    return BatchPredictionResult(
        model_name=model_name,
        results=results,
        total_inference_time_ms=round(elapsed_ms, 2),
        batch_size=len(files),
    )
