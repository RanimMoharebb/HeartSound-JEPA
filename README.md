# HeartSound-JEPA
### Self-Supervised Heart Sound Representation Learning using Audio-JEPA

<p align="center">

A research framework for learning robust heart sound representations using **Audio-JEPA (Joint Embedding Predictive Architecture)**.

Moving beyond contrastive learning toward predictive self-supervised learning for phonocardiogram (PCG) analysis.

</p>

---

# Overview

HeartSound-JEPA is a research project focused on learning high-quality representations from **heart sound (PCG) recordings** using modern **self-supervised learning**.

Unlike previous approaches based on **TS2Vec** and **Supervised Contrastive Learning (SupCon)**, this project adopts **Audio-JEPA**, where the model learns by predicting latent representations of masked audio regions instead of relying on positive and negative sample pairs.

The learned encoder is intended to serve as a general-purpose representation model that can later be adapted for:

- Heart sound classification
- Cardiac abnormality detection
- Mobile recording analysis
- Clinical decision support
- Explainable AI
- Transfer learning
- Retrieval tasks
- Future downstream medical applications

---

# Why This Repository?

This repository represents the **next research stage** of the heart sound representation learning project.

Instead of extending previous repositories that were centered around **TS2Vec** and **contrastive learning**, a new repository was created to provide:

- a cleaner architecture
- modular implementation
- reproducible experiments
- easier maintenance
- future scalability
- support for Audio-JEPA
- standardized preprocessing and evaluation

Previous repositories remain preserved as historical research milestones and reference implementations.

---

# Main Features

- Audio-JEPA self-supervised pretraining
- EMA Target Encoder
- Predictor Network
- Masked latent prediction
- Unified preprocessing pipeline
- Multi-dataset support
- Phone recording preprocessing
- Modular dataset builder
- Explainability modules
- Evaluation framework
- Future-ready research architecture

---

# Project Architecture

## Phase 1 — Dataset Preparation

<p align="center">
<img src="docs/architecture/Phase%201.png" width="900">
</p>

This phase prepares recordings from multiple datasets into a standardized training format.

Main steps include:

- Audio loading
- Signal preprocessing
- Segmentation
- Quality assessment
- Optional augmentation
- Mel spectrogram generation
- Metadata generation
- Dataset indexing

Output

- Mel spectrogram segments

These become the training samples

---

## Phase 2 — Audio-JEPA Pretraining

<p align="center">
<img src="docs/architecture/Phase%202.png" width="900">
</p>

The model learns meaningful representations without labels.

Components include:

- Context Encoder
- Target Encoder
- Predictor
- EMA Teacher Updates
- JEPA Loss

The encoder learns to predict hidden representations rather than reconstructing the signal or comparing positive and negative pairs.



No reconstruction.
No decoder.
No pixel loss.

Only latent prediction.

Exactly how Audio-JEPA works. :contentReference[oaicite:5]{index=5}

After training

discard

- predictor
- EMA encoder

Keep only

- Context Encoder

This becomes the pretrained encoder.


---

## Phase 3 — Downstream Classification

<p align="center">
<img src="docs/architecture/Phase%203.png" width="900">
</p>

classification head (= Pooling)

After self-supervised pretraining, the learned encoder is reused for downstream tasks.

Current downstream task:

- Normal vs Abnormal heart sound classification

Future downstream tasks can be integrated without modifying the pretrained encoder.

---

# Overall Pipeline

```text
Raw Audio
      │
      ▼
Audio Preprocessing
      │
      ▼
Segmentation
      │
      ▼
Quality Assessment
      │
      ▼
Optional Augmentation
      │
      ▼
Mel Spectrogram Generation
      │
      ▼
Dataset Builder
      │
      ▼
HeartSoundDataset
      │
      ▼
Audio-JEPA Pretraining
      │
      ▼
Encoder Embeddings
      │
      ▼
Pooling
      │
      ▼
Classifier
      │
      ▼
Evaluation
      │
      ▼
Inference
```

---

# Repository Structure

```text
HeartSound-JEPA/
│
├── .gitignore
├── main.py
├── README.md
├── requirements.txt
│
├── configs/
│   ├── dataset.yaml
│   ├── model.yaml
│   └── train.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   │   ├── checkpoints/
│   │   ├── signals/
│   │   └── spectrograms/
│   ├── metadata/
│   └── splits/
│
├── database/
│   ├── database.py
│   ├── schema.py
│   ├── queries.py
│   ├── insert.py
│   ├── migrate.py
│   └── __init__.py
│
├── preprocessing/
│   ├── audio_preprocessing.py
│   ├── segmentation.py
│   ├── augmentation.py
│   ├── mel_spectrogram.py
│   ├── dataset_merger.py
│   ├── dataset_builder.py
│   ├── dataset_index.py
│   ├── quality_assessment.py
│   ├── pcgify_phone_audio.py
│   └── preprocess_dataset.py
│
├── datasets/
│   ├── heart_sound_dataset.py
│   └── masking.py
│
├── models/
│   ├── encoder.py
│   ├── target_encoder.py
│   ├── predictor.py
│   ├── pooling.py
│   └── classifier.py
│
├── training/
│   ├── train_jepa.py
│   ├── train_classifier.py
│   ├── ema.py
│   └── losses.py
│
├── evaluation/
│   ├── evaluate.py
│   ├── metrics.py
│   ├── roc_curve.py
│   ├── confusion_matrix.py
│   └── embedding_visualization.py
│
├── explainability/
│   ├── gradcam.py
│   ├── attention_maps.py
│   └── feature_maps.py
│
├── inference/
│   ├── predict.py
│   └── recording_inference.py
│
├── utils/
│   ├── config.py
│   ├── logger.py
│   ├── checkpoint.py
│   ├── seed.py
│   └── device.py
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_dataset.py
│   ├── test_model.py
│   └── test_training.py
│
├── docs/
│   ├── ARCHITECTURE_EVOLUTION.md
│   └── architecture/
│       ├── Phase 1.png
│       ├── Phase 2.png
│       └── Phase 3.png
│
├── checkpoints/
├── outputs/
│   ├── figures/
│   ├── logs/
│   ├── plots/
│   └── predictions/
│
└── notebooks/

```
---

# Supported Datasets

The framework is designed to support multiple heart sound datasets, including:

- PhysioNet/CinC 2016
- HeartWave Dataset
- Future research datasets
- Smartphone heart sound recordings

---

# Project Status

The project is organized into multiple research and development phases. Each phase represents a major milestone in the evolution of the project.

| Phase | Status |
|--------|--------|
| Phase 1 — Literature Review & Domain Understanding | ✅ Complete |
| Phase 2 — Previous Repository Analysis | ✅ Complete |
| Phase 3 — Project Architecture & Design | ✅ Complete |
| Phase 4 — Migration Plan | 🚧 In Progress |
| Phase 5 — Data Preparation & Preprocessing Pipeline | ⏳ Pending |
| Phase 6 — Dataset Construction | ⏳ Pending |
| Phase 7 — Audio-JEPA Self-Supervised Learning | ⏳ Pending |
| Phase 8 — Downstream Classification | ⏳ Pending |
| Phase 9 — Evaluation & Benchmarking | ⏳ Pending |
| Phase 10 — Explainability & Visualization | ⏳ Pending |
| Phase 11 — Inference & Deployment | ⏳ Pending |

---

## Current Focus

The current work is focused on **Phase 3 — Project Architecture & Design**, including:

- Designing the complete Audio-JEPA pipeline
- Defining the project architecture
- Identifying reusable components from previous repositories
- Planning the preprocessing workflow
- Designing the training and evaluation framework
- Preparing the repository structure for implementation

---

## Development Roadmap

### ✅ Phase 1 — Literature Review & Domain Understanding
- Study heart sound analysis literature
- Understand PCG signal characteristics
- Review self-supervised learning methods

### ✅ Phase 2 — Previous Repository Analysis
- Analyze **Heart-Sound-main**
- Analyze **heart_sound_SupCon-main**
- Identify reusable modules
- Compare previous pipelines

### 🚧 Phase 3 — Project Architecture & Design
- Design the Audio-JEPA architecture
- Define preprocessing modules
- Design training pipeline
- Design evaluation framework

### ⏳ Phase 4 — Data Preparation & Preprocessing Pipeline
- Audio preprocessing
- Signal segmentation
- Quality assessment
- Phone-to-PCG processing
- Mel spectrogram generation

### ⏳ Phase 5 — Dataset Construction
- Dataset Builder
- Dataset Index
- HeartSoundDataset
- Data splits
- Data augmentation

### ⏳ Phase 6 — Audio-JEPA Self-Supervised Learning
- Encoder
- Target Encoder
- Predictor
- EMA updates
- JEPA loss
- Pretraining

### ⏳ Phase 7 — Downstream Classification
- Pooling strategies
- Linear classifier
- Fine-tuning experiments

### ⏳ Phase 8 — Evaluation & Benchmarking
- Performance metrics
- ROC curves
- Confusion matrix
- Embedding visualization
- Baseline comparison

### ⏳ Phase 9 — Explainability & Visualization
- Grad-CAM
- Attention maps
- Feature visualization

### ⏳ Phase 10 — Inference & Deployment
- Prediction pipeline
- Mobile recording inference
- Checkpoint loading
- Model export

---

# Documentation

Detailed project documentation is available in the **docs/** directory.

| Document | Description |
|-----------|-------------|
| **docs/ARCHITECTURE_EVOLUTION.md** | Research evolution, previous repositories, design decisions, architecture transition, and code reuse strategy |
| **docs/ARCHITECTURE.md** *(Coming Soon)* | Complete system architecture |
| **docs/PIPELINE.md** *(Coming Soon)* | End-to-end preprocessing and training pipeline |
| **docs/DATASETS.md** *(Coming Soon)* | Dataset preparation and organization |
| **docs/TRAINING.md** *(Coming Soon)* | Training procedures and configuration |

---

# Research Direction

This repository explores the transition from **contrastive representation learning** toward **predictive representation learning** for heart sound analysis.

The central research objective is to investigate whether **Audio-JEPA** can learn more informative and transferable heart sound representations than previous approaches such as TS2Vec and Supervised Contrastive Learning.

---

# Acknowledgements

This work builds upon previous internal research involving:

- Heart sound preprocessing
- TS2Vec representation learning
- Supervised Contrastive Learning (SupCon)

Validated preprocessing techniques and engineering practices are reused whenever appropriate, while the core learning framework has been redesigned around Audio-JEPA.

For detailed information about the evolution of the project, previous repositories, and code reuse strategy, please refer to:

**📖 `docs/ARCHITECTURE_EVOLUTION.md`**

