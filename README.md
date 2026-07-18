# HeartSound-JEPA
### Self-Supervised Heart Sound Representation Learning using Audio-JEPA

<p align="center">

Building the next generation of **heart sound representation learning**
by replacing contrastive learning with **Audio-JEPA (Joint Embedding Predictive Architecture)**.

</p>

---

# Overview

HeartSound-JEPA is a research project focused on learning robust representations from **phonocardiogram (PCG) recordings** using **self-supervised learning**.

Unlike previous work that relies on **contrastive learning (TS2Vec, SupCon)**, this project adopts the **Audio-JEPA paradigm**, where the model learns by **predicting latent representations of masked audio regions** rather than comparing positive and negative pairs.

The goal is to build a reusable encoder that can later be used for:

- Heart sound classification
- Disease detection
- Explainability
- Mobile heart sound analysis
- Retrieval
- Clinical downstream tasks

---

# Motivation

This repository is **not** a continuation of previous repositories.

Instead, it is a complete redesign intended to provide:

- cleaner architecture
- modular codebase
- reproducible experiments
- easier future research
- support for multiple datasets
- Audio-JEPA instead of TS2Vec

The previous repositories contained valuable research and experimental implementations, but over time they became difficult to extend because preprocessing, training, evaluation, and experiments were tightly coupled.

This repository rebuilds the pipeline from the ground up while reusing validated components whenever appropriate.

---

# Main Contributions

- Audio-JEPA pretraining pipeline
- EMA Teacher Encoder
- Predictor Network
- Self-supervised masked prediction
- Multi-dataset support
- Phone recording preprocessing
- Dataset indexing system
- Modular preprocessing
- Evaluation pipeline
- Explainability support
- Production-ready project structure

---

# Project Architecture

## Phase 1 — Dataset Preparation

<p align="center">
<img src="docs/architecture/Phase%201.png" width="900">
</p>

This stage prepares raw recordings from multiple datasets into a unified training format.

Steps include:

- loading recordings
- preprocessing
- segmentation
- quality assessment
- optional augmentation
- spectrogram generation
- metadata creation
- dataset indexing

---

## Phase 2 — Audio-JEPA Pretraining

<p align="center">
<img src="docs/architecture/Phase%202.png" width="900">
</p>

During self-supervised learning:

- Context Encoder processes visible regions.
- Target Encoder processes masked regions.
- Predictor estimates latent representations.
- Teacher weights are updated using EMA.

No labels are required during this stage.

---

## Phase 3 — Downstream Classification

<p align="center">
<img src="docs/architecture/Phase%203.png" width="900">
</p>

After pretraining:

- Encoder weights are frozen or fine-tuned.
- Global pooling generates embeddings.
- Classifier predicts:
  - Normal
  - Abnormal

Additional downstream tasks can easily be added.

---

# Repository Structure

```text
HeartSound-JEPA/

├── configs/
├── data/
├── database/
├── preprocessing/
├── datasets/
├── models/
├── training/
├── evaluation/
├── explainability/
├── inference/
├── utils/
├── checkpoints/
├── outputs/
├── notebooks/
├── tests/
├── docs/
├── main.py
├── requirements.txt
└── README.md
```

---

# Planned Pipeline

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
Augmentation (optional)
      │
      ▼
Mel Spectrogram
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
Classifier Training
      │
      ▼
Evaluation
      │
      ▼
Inference
```

---

# Datasets

The framework is designed to support multiple heart sound datasets, including:

- PhysioNet/CinC 2016
- HeartWave Dataset
- Future custom datasets
- Smartphone recordings

---

# Project Status

| Module | Status |
|---------|--------|
| Project Structure | ✅ |
| Documentation | ✅ |
| Audio Preprocessing | 🚧 |
| Dataset Builder | 🚧 |
| Audio-JEPA Encoder | 🚧 |
| Predictor | 🚧 |
| EMA Teacher | 🚧 |
| Pretraining | 🚧 |
| Classifier | 🚧 |
| Evaluation | 🚧 |
| Explainability | 🚧 |

---

# Roadmap

- [x] Create repository
- [x] Design architecture
- [x] Modular project structure
- [ ] Audio preprocessing
- [ ] Dataset builder
- [ ] Audio-JEPA encoder
- [ ] EMA target encoder
- [ ] Predictor network
- [ ] JEPA loss
- [ ] Self-supervised pretraining
- [ ] Linear probing
- [ ] Fine tuning
- [ ] Explainability
- [ ] Mobile recording evaluation
- [ ] Benchmark against TS2Vec
- [ ] Research paper

---

# Acknowledgements

This repository builds upon insights obtained from previous internal research projects involving:

- TS2Vec-based heart sound representation learning
- Supervised Contrastive Learning (SupCon)

Several preprocessing ideas and evaluation methodologies are reused and extended.

The implementation itself is a complete redesign centered around the Audio-JEPA learning paradigm.

---

# License

This repository is intended for academic research and educational purposes.

---

# Author

**Ranim Mohareb**

AI Researcher • Full Stack Engineer • Deep Learning Researcher

Alexandria, Egypt

---
