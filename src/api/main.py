"""
FastAPI inference server for MedXpert-AI.

Provides REST endpoints for medical image classification,
batch prediction, and Grad-CAM explainability.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import predict, explain
from src.config.model_registry import ModelRegistry
from src.config.settings import Settings

logger = logging.getLogger(__name__)

settings = Settings()
model_registry = ModelRegistry()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: load models on startup, cleanup on shutdown."""
    logger.info("Starting MedXpert-AI inference server...")
    logger.info(
        "Device: %s | Workers: %d | Model dir: %s",
        settings.device,
        settings.num_workers,
        settings.model_dir,
    )

    # Pre-load registered models
    model_registry.load_from_directory(settings.model_dir)
    loaded = model_registry.list_models()
    logger.info("Loaded %d model(s): %s", len(loaded), loaded)

    # Store in app state for access by route handlers
    app.state.model_registry = model_registry
    app.state.settings = settings
    app.state.device = torch.device(settings.device)

    yield

    # Cleanup
    logger.info("Shutting down MedXpert-AI inference server.")
    model_registry.unload_all()


app = FastAPI(
    title="MedXpert-AI",
    description=(
        "Production-grade medical image classification API. "
        "Supports chest X-ray pathology detection, diabetic retinopathy "
        "grading, ensemble inference, and Grad-CAM explainability."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route modules
app.include_router(predict.router, prefix="/api/v1", tags=["Prediction"])
app.include_router(explain.router, prefix="/api/v1", tags=["Explainability"])


@app.get("/", tags=["Health"])
async def root() -> dict[str, str]:
    """Root endpoint with service information."""
    return {
        "service": "MedXpert-AI",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str | int]:
    """Health check endpoint for monitoring and load balancers."""
    loaded_models = model_registry.list_models()
    return {
        "status": "healthy",
        "models_loaded": len(loaded_models),
        "device": settings.device,
        "gpu_available": torch.cuda.is_available(),
    }
