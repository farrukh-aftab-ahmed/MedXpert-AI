"""
Explainability endpoints for Grad-CAM heatmap generation.
"""

from __future__ import annotations

import base64
import io
import logging
import time
from typing import Optional

import numpy as np
import torch
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.data.preprocessing import MedicalImagePreprocessor
from src.models.explainability import GradCAMExplainer

logger = logging.getLogger(__name__)
router = APIRouter()

preprocessor = MedicalImagePreprocessor(target_size=(224, 224), apply_clahe=True)


class ExplainResult(BaseModel):
    """Schema for Grad-CAM explainability result."""

    model_name: str
    target_class: int
    predicted_class: int
    confidence: float
    heatmap_base64: str
    overlay_base64: str
    inference_time_ms: float


def _numpy_to_base64_png(array: np.ndarray) -> str:
    """Convert a numpy image array to a base64-encoded PNG string."""
    from PIL import Image

    if array.dtype != np.uint8:
        array = ((array - array.min()) / (array.max() - array.min() + 1e-8) * 255).astype(
            np.uint8
        )

    img = Image.fromarray(array)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@router.post("/explain", response_model=ExplainResult)
async def explain_prediction(
    request: Request,
    file: UploadFile = File(..., description="Medical image file"),
    model_name: str = Form(default="default"),
    target_class: Optional[int] = Form(
        default=None,
        description="Target class for Grad-CAM. If None, uses predicted class.",
    ),
    target_layer: Optional[str] = Form(
        default=None,
        description="Target convolutional layer name. Auto-detected if None.",
    ),
    alpha: float = Form(
        default=0.4,
        description="Heatmap overlay transparency (0.0 to 1.0).",
    ),
) -> ExplainResult:
    """
    Generate a Grad-CAM explainability heatmap for a prediction.

    Returns the raw heatmap and an overlay on the original image,
    both as base64-encoded PNG images.
    """
    registry = request.app.state.model_registry
    device = request.app.state.device

    model = registry.get_model(model_name)
    if model is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found.",
        )

    # Read and preprocess image
    try:
        import cv2

        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Failed to decode image.")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = preprocessor.preprocess(image).unsqueeze(0).to(device)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Image processing failed: {exc}",
        )

    # Generate Grad-CAM
    start_time = time.perf_counter()
    try:
        explainer = GradCAMExplainer(model, target_layer=target_layer)

        # Get prediction first
        model.eval()
        with torch.no_grad():
            pred_result = model.predict(tensor)

        predicted_class = pred_result["predicted_class"].item()
        confidence = pred_result["confidence"].item()

        effective_target = target_class if target_class is not None else predicted_class
        heatmap = explainer.generate(tensor, class_index=effective_target)

        # Create overlay
        resized_original = cv2.resize(image_rgb, (224, 224))
        overlay = GradCAMExplainer.create_overlay(
            resized_original, heatmap, alpha=alpha
        )
        colored_heatmap = GradCAMExplainer.apply_colormap(heatmap)

        explainer.cleanup()
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Grad-CAM generation failed: {exc}",
        )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    logger.info(
        "Explain: model=%s target_class=%d predicted=%d conf=%.4f time=%.1fms",
        model_name,
        effective_target,
        predicted_class,
        confidence,
        elapsed_ms,
    )

    return ExplainResult(
        model_name=model_name,
        target_class=effective_target,
        predicted_class=predicted_class,
        confidence=round(confidence, 4),
        heatmap_base64=_numpy_to_base64_png(colored_heatmap),
        overlay_base64=_numpy_to_base64_png(overlay),
        inference_time_ms=round(elapsed_ms, 2),
    )


@router.post("/explain/image", tags=["Explainability"])
async def explain_prediction_image(
    request: Request,
    file: UploadFile = File(...),
    model_name: str = Form(default="default"),
    target_class: Optional[int] = Form(default=None),
    target_layer: Optional[str] = Form(default=None),
    alpha: float = Form(default=0.4),
) -> StreamingResponse:
    """
    Generate and return the Grad-CAM overlay as a downloadable PNG image.

    Unlike /explain which returns base64, this endpoint streams the
    overlay image directly for easy viewing and integration.
    """
    result = await explain_prediction(
        request=request,
        file=file,
        model_name=model_name,
        target_class=target_class,
        target_layer=target_layer,
        alpha=alpha,
    )

    image_bytes = base64.b64decode(result.overlay_base64)
    return StreamingResponse(
        io.BytesIO(image_bytes),
        media_type="image/png",
        headers={"Content-Disposition": "attachment; filename=gradcam_overlay.png"},
    )
