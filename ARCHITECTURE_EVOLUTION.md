# Project Evolution
## From TS2Vec & Supervised Contrastive Learning to Audio-JEPA for Heart Sound Representation Learning

---

# Background

This repository is **not a replacement** for the previous repositories, nor is it a simple continuation of them.

It represents the next stage of the research, introducing a fundamentally different self-supervised learning paradigm (**Audio-JEPA**) while preserving and extending the useful engineering components developed previously.

Rather than modifying the existing repositories extensively, a new repository was created to:

- keep previous work reproducible
- preserve experimental history
- avoid mixing fundamentally different architectures
- maintain clean version control
- build a modular research framework for future work

---

# Repository 1
## Heart-Sound-main

### Purpose

This repository focused primarily on **heart sound preprocessing**, **traditional feature extraction**, and **TS2Vec embedding generation**.

It also included experiments on MFCC-based classification models and benchmarking of learned embeddings.

### Main Components

- Audio preprocessing
- Signal segmentation
- MFCC feature extraction
- TS2Vec embedding generation
- Embedding benchmarking
- Mobile-to-PCG preprocessing
- Multiple CNN experiments

### Pipeline

```text
Raw PCG
      │
      ▼
Preprocessing
      │
      ▼
Segmentation
      │
      ▼
Two parallel directions

(A)
MFCC Extraction
      │
      ▼
CNN Classifiers

(B)
TS2Vec Training
      │
      ▼
Embedding Generation
      │
      ▼
Embedding Benchmarking
```

### Strengths

- Comprehensive preprocessing
- MFCC pipeline
- TS2Vec embedding generation
- Benchmarking framework
- Mobile recording preprocessing

### Limitations

- Multiple disconnected experiments
- No unified training framework
- Limited modularity
- No modern self-supervised architecture beyond TS2Vec

---

# Repository 2
## heart_sound_SupCon-main

### Purpose

This repository focused on improving representation learning using a two-stage contrastive learning strategy.

It implemented:

- TS2Vec self-supervised pretraining
- Supervised Contrastive Learning (SupCon)
- Linear classifier training

### Pipeline

```text
Raw Recordings
      │
      ▼
Preprocessing
      │
      ▼
Stage 1
Self-Supervised TS2Vec
      │
      ▼
Pretrained Encoder
      │
      ▼
Stage 2
Supervised Contrastive Learning
      │
      ▼
Improved Encoder
      │
      ▼
Linear Classifier
      │
      ▼
Evaluation
```

### Strengths

- Strong contrastive learning pipeline
- Recording-level training
- Good representation learning
- Well-structured training stages

### Limitations

- Fully dependent on contrastive learning
- Requires positive/negative pair construction
- Limited scalability
- Older SSL paradigm compared to JEPA-style predictive learning

---


# Repository Lineage

The current repository is the result of the natural evolution of previous research efforts rather than an independent project developed from scratch.

Each repository addressed a different research question and contributed specific components that were either preserved, improved, or replaced in the next stage.

```text
                           Research Evolution

        Heart-Sound-main
  (Preprocessing + MFCC + TS2Vec Embeddings)
                     │
                     │
      Reused preprocessing components
      Improved understanding of PCG signals
                     │
                     ▼
      heart_sound_SupCon-main
(TS2Vec + Supervised Contrastive Learning)
                     │
                     │
     Reused training workflow
     Reused evaluation strategy
     Reused preprocessing concepts
                     │
                     ▼
 Heart-Sound-Representation-Learning
      (Audio-JEPA Representation Learning)

        ✓ Modular Architecture
        ✓ Audio-JEPA Pretraining
        ✓ EMA Target Encoder
        ✓ Predictor Network
        ✓ Mel Spectrogram Pipeline
        ✓ Dataset Builder
        ✓ Unified Preprocessing
        ✓ Improved Evaluation
        ✓ Explainability Modules
        ✓ Future Research Platform
```

## Evolution Summary

The progression of the research can be summarized as follows:

| Repository | Primary Contribution | Research Focus |
|------------|----------------------|----------------|
| **Heart-Sound-main** | Heart sound preprocessing, MFCC-based experiments, TS2Vec embedding generation and benchmarking | Establishing a robust preprocessing and feature extraction pipeline |
| **heart_sound_SupCon-main** | Two-stage self-supervised and supervised contrastive learning using TS2Vec | Improving learned representations through contrastive learning |
| **Heart-Sound-Representation-Learning** | Audio-JEPA-based self-supervised representation learning with a modular and extensible architecture | Next-generation predictive representation learning for heart sounds |

Rather than replacing previous work, the new repository consolidates the engineering experience gained from earlier repositories while introducing a fundamentally different learning paradigm. Existing components are reused whenever appropriate, whereas the core learning framework has been redesigned around **Audio-JEPA**, enabling a cleaner, more modular, and more scalable research platform.

---


# Why Create a New Repository?

Although both repositories contain valuable work, the objective of this research has changed significantly.

The new project introduces **Audio-JEPA**, which differs fundamentally from TS2Vec and contrastive learning.

Instead of adapting the previous repositories through numerous modifications, a new repository provides:

- cleaner architecture
- better maintainability
- reproducible experiments
- modular implementation
- easier future extensions

The previous repositories remain preserved as reference implementations.

---

# New Research Objectives

The new repository aims to:

- migrate from TS2Vec to Audio-JEPA
- improve representation learning
- support multiple datasets
- build a modular preprocessing pipeline
- support future explainability methods
- improve evaluation
- simplify experimentation
- support downstream clinical tasks

---

# New Architecture

```text
Raw Datasets
        │
        ▼
Dataset Merger
        │
        ▼
Quality Assessment
        │
        ▼
Audio Preprocessing
        │
        ▼
Segmentation
        │
        ▼
Mel Spectrogram Generation
        │
        ▼
Mask Generation
        │
        ▼
────────────────────────────
Stage 1
Audio-JEPA Pretraining
────────────────────────────
        │
Online Encoder
        │
Predictor
        │
JEPA Loss
        │
EMA Target Encoder
        ▼
Pretrained Encoder
        │
────────────────────────────
Stage 2
Classifier Training
────────────────────────────
        │
Pooling
        │
Classifier
        │
Evaluation
        ▼
Final Prediction
```

---

# New Pipeline

```text
Raw Audio
      │
      ▼
Dataset Builder
      │
      ▼
Preprocessing
      │
      ▼
Spectrogram Generation
      │
      ▼
Masking
      │
      ▼
Audio-JEPA Pretraining
      │
      ▼
Frozen Encoder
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

# Code Reuse Strategy

This project intentionally reuses well-tested components from previous repositories whenever appropriate.

## Reused from Heart-Sound-main

- audio preprocessing
- phone-to-PCG conversion
- signal segmentation
- preprocessing utilities
- benchmarking ideas
- evaluation concepts

## Reused from heart_sound_SupCon-main

- training workflow structure
- dataset preparation logic
- recording-level processing
- evaluation strategy
- classifier pipeline

---

# Newly Implemented Components

The following modules are completely redesigned for this repository:

### Preprocessing

- dataset builder
- dataset index
- dataset merger
- quality assessment
- Mel spectrogram generation
- augmentation pipeline

### Models

- Audio-JEPA encoder
- target encoder
- predictor network
- pooling module
- classifier

### Training

- JEPA training
- EMA updates
- JEPA loss
- classifier training

### Evaluation

- embedding visualization
- metrics
- ROC analysis
- confusion matrix
- model evaluation

### Explainability

- Grad-CAM
- attention visualization

### Inference

- prediction pipeline
- recording inference

---

# Research Contributions

Compared to the previous repositories, this project introduces:

- Audio-JEPA self-supervised learning
- predictive representation learning instead of contrastive learning
- EMA target encoder
- masked context prediction
- modular project architecture
- cleaner preprocessing pipeline
- improved maintainability
- standardized evaluation
- future-ready explainability support
- scalable research framework

---

# Final Remarks

This repository represents the next generation of the heart sound representation learning project.

Rather than replacing previous work, it builds upon the engineering foundations established in earlier repositories while introducing a modern self-supervised learning framework based on Audio-JEPA.

The previous repositories remain valuable references for preprocessing methods, experimental baselines, and historical comparisons, while this repository serves as the primary platform for ongoing research and future development.
