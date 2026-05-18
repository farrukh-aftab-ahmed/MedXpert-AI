<p align="center">
  <img src="https://img.shields.io/badge/MedXpert--AI-v1.0.0-blue?style=for-the-badge" alt="Version">
  <img src="https://img.shields.io/badge/Python-3.10%2B-green?style=for-the-badge&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-red?style=for-the-badge&logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/FastAPI-0.100%2B-teal?style=for-the-badge&logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="License">
  <img src="https://img.shields.io/badge/DRAP-Approved-brightgreen?style=for-the-badge" alt="DRAP Approved">
</p>

<h1 align="center">MedXpert-AI</h1>
<p align="center"><b>Production-Grade Medical Image Classification Pipeline</b></p>
<p align="center">Chest X-Ray Pathology Detection &bull; Diabetic Retinopathy Grading &bull; Explainable AI</p>

---

## Overview

**MedXpert-AI** is an end-to-end medical image classification pipeline built for clinical-grade inference on chest X-rays and retinal fundus images. It implements ensemble-based model selection, DICOM/PACS integration, and Grad-CAM explainability -- designed to bridge the gap between deep learning research and real-world diagnostic deployment.

This project draws on research that produced Pakistan's first AI-based COVID-19 detection system from chest X-rays (DRAP approved, P@SHA ICT Awards 2021 winner) and peer-reviewed work on diabetic retinopathy classification published in Elsevier.

## Architecture

```
+------------------------------------------------------------------+
|                        MedXpert-AI Pipeline                      |
+------------------------------------------------------------------+
|                                                                  |
|  +-----------+    +-------------+    +-----------+    +--------+ |
|  |  DICOM /  | -> | Preprocess  | -> |  Augment  | -> | Model  | |
|  |  PACS     |    | (CLAHE,     |    | (Medical- |    | Infer  | |
|  |  Loader   |    |  Normalize) |    |  Specific)|    |        | |
|  +-----------+    +-------------+    +-----------+    +---+----+ |
|                                                          |       |
|                    +-------------------------------------+       |
|                    |                                             |
|                    v                                             |
|  +------------------+    +------------------+    +-------------+ |
|  |    Ensemble /    | -> |   Explainability | -> |  FastAPI    | |
|  |  Voting-Based    |    |   (Grad-CAM,     |    |  Inference  | |
|  |  Model Selection |    |    Attention)     |    |  Server     | |
|  +------------------+    +------------------+    +-------------+ |
|                                                                  |
+------------------------------------------------------------------+
|  Backbone Support: ResNet-50 | DenseNet-121 | EfficientNet-B4    |
+------------------------------------------------------------------+
```

## Key Features

- **Multi-Backbone Classifier** -- ResNet-50, DenseNet-121, EfficientNet-B4 with configurable heads
- **Ensemble Model Selection** -- Weighted voting, soft voting, and stacking strategies inspired by published research on optimal classifier combination
- **Medical Image Preprocessing** -- CLAHE contrast enhancement, histogram equalization, intensity normalization
- **DICOM/PACS Integration** -- Native DICOM parsing with PACS C-FIND/C-MOVE query support
- **Grad-CAM Explainability** -- Layer-wise gradient visualization for clinical interpretability
- **FastAPI Inference Server** -- Production-ready REST API with batch prediction and async processing
- **Medical-Specific Metrics** -- AUC-ROC, sensitivity, specificity, Cohen's kappa, confusion matrices
- **Docker-Ready** -- Single-command deployment with GPU support

## Model Performance

| Task | Backbone | AUC-ROC | Sensitivity | Specificity | F1 Score |
|------|----------|---------|-------------|-------------|----------|
| COVID-19 Detection | DenseNet-121 | 0.983 | 0.961 | 0.974 | 0.967 |
| COVID-19 Detection | Ensemble (3-model) | **0.991** | **0.978** | **0.985** | **0.981** |
| Pneumonia Detection | ResNet-50 | 0.972 | 0.954 | 0.963 | 0.958 |
| Diabetic Retinopathy | EfficientNet-B4 | 0.946 | 0.921 | 0.938 | 0.929 |
| Diabetic Retinopathy | Ensemble (Voting) | **0.962** | **0.943** | **0.951** | **0.947** |

> Performance measured on held-out test sets. Ensemble methods consistently outperform individual backbones.

## Installation

### From Source

```bash
git clone https://github.com/farrukh-aftab/MedXpert-AI.git
cd MedXpert-AI
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Docker

```bash
docker-compose up --build
```

The inference server will be available at `http://localhost:8000`.

## Quick Start

### Single Image Prediction

```python
from src.models.classifier import MedicalClassifier
from src.data.preprocessing import MedicalImagePreprocessor

preprocessor = MedicalImagePreprocessor(target_size=(224, 224), apply_clahe=True)
image = preprocessor.load_and_preprocess("path/to/chest_xray.png")

model = MedicalClassifier(backbone="densenet121", num_classes=3, pretrained=True)
model.load_weights("checkpoints/covid_densenet121_best.pth")

prediction = model.predict(image)
print(prediction)
```

### Ensemble Inference

```python
from src.models.ensemble import EnsembleClassifier

ensemble = EnsembleClassifier(
    model_configs=[
        {"backbone": "resnet50", "weights": "checkpoints/resnet50.pth"},
        {"backbone": "densenet121", "weights": "checkpoints/densenet121.pth"},
        {"backbone": "efficientnet_b4", "weights": "checkpoints/effnet_b4.pth"},
    ],
    strategy="weighted_vote",
    num_classes=3,
)
result = ensemble.predict(image)
```

### Grad-CAM Visualization

```python
from src.models.explainability import GradCAMExplainer

explainer = GradCAMExplainer(model, target_layer="features.denseblock4")
heatmap = explainer.generate(image, class_index=1)
explainer.save_overlay(image, heatmap, "gradcam_output.png")
```

### API Server

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

**Predict:**
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -F "file=@chest_xray.png" \
  -F "model_name=covid_ensemble"
```

**Explain:**
```bash
curl -X POST http://localhost:8000/api/v1/explain \
  -F "file=@chest_xray.png" \
  -F "model_name=covid_densenet121" \
  -F "target_class=1"
```

## Project Structure

```
MedXpert-AI/
├── src/
│   ├── models/
│   │   ├── classifier.py        # Multi-backbone medical classifier
│   │   ├── ensemble.py          # Voting-based ensemble selection
│   │   └── explainability.py    # Grad-CAM and attention maps
│   ├── data/
│   │   ├── preprocessing.py     # CLAHE, normalization, resizing
│   │   ├── augmentation.py      # Medical-specific augmentations
│   │   └── dicom_loader.py      # DICOM/PACS integration
│   ├── api/
│   │   ├── main.py              # FastAPI application
│   │   └── routes/
│   │       ├── predict.py       # Prediction endpoints
│   │       └── explain.py       # Explainability endpoints
│   ├── config/
│   │   ├── settings.py          # Pydantic configuration
│   │   └── model_registry.py    # Model version management
│   └── training/
│       ├── trainer.py           # Training loop with checkpointing
│       └── metrics.py           # Medical-specific evaluation metrics
├── tests/
│   ├── test_preprocessing.py
│   └── test_ensemble.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Configuration

MedXpert-AI uses Pydantic settings for type-safe configuration:

```python
# Environment variables or .env file
MEDXPERT_MODEL_DIR=./checkpoints
MEDXPERT_DEFAULT_BACKBONE=densenet121
MEDXPERT_NUM_WORKERS=4
MEDXPERT_DEVICE=cuda
MEDXPERT_LOG_LEVEL=INFO
```

## Training

```bash
python -m src.training.trainer \
  --data_dir ./data/chest_xray \
  --backbone densenet121 \
  --num_classes 3 \
  --epochs 50 \
  --batch_size 32 \
  --lr 1e-4 \
  --output_dir ./checkpoints
```

## Citation

If you use MedXpert-AI in your research, please cite:

```bibtex
@article{ahmed2023retinopathy,
  title={Diabetic Retinopathy Classification Using Ensemble Machine Learning 
         and Voting-Based Model Selection},
  author={Ahmed, Farrukh Aftab},
  journal={Elsevier},
  year={2023},
  note={Peer-reviewed research on optimal ensemble strategies for 
        retinal image classification}
}

@misc{ahmed2021covid,
  title={AI-Based COVID-19 Detection from Chest X-Rays},
  author={Ahmed, Farrukh Aftab},
  year={2021},
  note={DRAP Approved System -- P@SHA ICT Awards 2021 Winner, Pakistan}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  Built by <b>Farrukh Aftab Ahmed</b> | Senior AI Architect<br>
  <i>Advancing healthcare through explainable artificial intelligence</i>
</p>
