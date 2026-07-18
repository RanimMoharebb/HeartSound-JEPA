# Heart Sound Classification Research
## Architecture Evolution & Migration Plan

This document summarizes:

1. The architecture of **Repository 1** (Original TS2Vec Heart Sound Project)
2. The architecture of **Repository 2** (Medical Heart Sound Classification Project)
3. The proposed **new unified architecture**
4. Which files were reused
5. Which files will be newly implemented
6. Overall project workflow

---

# Repository 1 (Original TS2Vec Project)

## Purpose

Self-supervised representation learning using TS2Vec followed by supervised contrastive learning and a downstream classifier.

## Pipeline

```text
Raw PCG Recordings
        │
        ▼
preprocess_supcon.py
        │
        ├── Resample (1000 Hz)
        ├── Bandpass Filter
        ├── Robust Normalization
        │
        ▼
all_signals.npy
all_labels.npy
        │
        ▼
Stage 1
stage1_unsupervised.py
        │
        ├── Random 5-second windows
        ├── Data augmentation
        ├── TS2Vec Encoder
        ├── Projection Head
        └── NT-Xent Loss
        │
        ▼
ts2vec_unsupervised_backbone.pt
        │
        ▼
Stage 2
run_supcon.py
        │
        ├── Recording-level split
        ├── Sliding windows
        ├── Weighted sampler
        ├── Supervised Contrastive Loss
        └── Fine-tune Encoder
        │
        ▼
Embeddings
        │
        ▼
Stage 3
train_classifier.py
        │
        ├── Logistic Regression
        ├── Accuracy
        ├── F1
        ├── ROC-AUC
        ├── Sensitivity
        └── Specificity
```

---

## Main Files

```
model.py
stage1_unsupervised.py
run_supcon.py
train_classifier.py
preprocess_supcon.py
pcgify_phone_audio.py
```

---

## Strengths

- TS2Vec-inspired encoder
- SimCLR pretraining
- Supervised Contrastive Learning
- Recording-level split
- Strong numerical stability
- Good preprocessing

---

## Weaknesses

- Binary classification only
- Logistic Regression only
- No explainability
- No confidence estimation
- No signal quality assessment
- No mobile recording validation
- No embedding improvements

---

# Repository 2 (Medical Heart Sound Classification Project)

## Purpose

Traditional heart sound preprocessing and feature extraction.

Instead of representation learning, it focused on preprocessing and handcrafted features.

## Pipeline

```text
Raw Audio
      │
      ▼
audio_preprocessing.py
      │
      ├── Mono conversion
      ├── Remove DC
      ├── Normalize
      ├── Bandpass
      ├── Median Denoising
      │
      ▼
segmentation.py
      │
      ▼
2-second Segments
      │
      ▼
MFCC Extraction
      │
      ▼
MFCC Features
```

---

## Main Files

```
audio_preprocessing.py
preprocess_pipeline.py
segmentation.py
preprocess_pcg.py
mfcc_build.py
```

---

## Strengths

- Clean preprocessing
- Signal denoising
- MFCC extraction
- Segmentation pipeline

---

## Weaknesses

- Uses handcrafted features
- No representation learning
- No contrastive learning
- No self-supervised learning
- No deep embeddings

---

# New Unified Architecture (Planned)

## Goal

Combine the strengths of both repositories while introducing several research contributions.

---

## Proposed Pipeline

```text
                Raw PCG Datasets
                        │
                        ▼
         Unified Preprocessing Pipeline
                        │
        ┌───────────────┼────────────────┐
        │               │                │
        ▼               ▼                ▼
 Dataset Cleaning   Signal Quality   Phone Audio
                     Assessment      Standardization
                        │
                        ▼
             Processed PCG Signals
                        │
                        ▼
        Stage 1: Self-Supervised Learning
                        │
        Improved TS2Vec Encoder
                        │
        Multiple Augmentations
                        │
        Contrastive Learning
                        │
                        ▼
             Pretrained Encoder
                        │
                        ▼
 Stage 2: Supervised Contrastive Fine-Tuning
                        │
       Improved Embedding Learning
                        │
                        ▼
              Frozen Encoder
                        │
                        ▼
         Embedding Extraction
                        │
        ┌───────────────┼─────────────────────┐
        │               │                     │
        ▼               ▼                     ▼
 Logistic      Explainability        Confidence Score
 Regression          │                     │
        │            ▼                     ▼
        └────────► Final Prediction ◄──────┘
                        │
                        ▼
           Recording-level Decision
                        │
                        ▼
          Real Phone Recording Testing
```

---

# Files Reused From Repository 1

```
model.py

stage1_unsupervised.py

run_supcon.py

train_classifier.py

preprocess_supcon.py

pcgify_phone_audio.py
```

---

# Files Reused From Repository 2

```
audio_preprocessing.py

segmentation.py

preprocess_pipeline.py

preprocess_pcg.py
```

(Some functions only.)

---

# New Files To Be Created

## Data Processing

```
dataset_merger.py
```

Merge multiple heart sound datasets.

---

```
quality_assessment.py
```

Detect

- noisy recordings
- clipped signals
- low SNR
- corrupted samples

---

```
augmentation.py
```

Centralize all augmentations

- Noise
- Time masking
- Scaling
- Time shift
- Magnitude warp
- Random crop

---

## Models

```
embedding_pooling.py
```

Compare

- Mean Pooling
- Max Pooling
- Attention Pooling

---

```
embedding_evaluation.py
```

Evaluate

- t-SNE
- UMAP
- Silhouette Score
- Cluster Separation

---

## Explainability

```
explainability.py
```

Generate

- Important windows
- Similar embeddings
- Decision explanation

---

## Confidence Estimation

```
confidence_estimation.py
```

Estimate prediction confidence using

- Softmax confidence
- Distance in embedding space
- Uncertainty score

---

## Evaluation

```
recording_inference.py
```

Convert

```
Window Predictions
        ↓
Majority Vote
        ↓
Recording Prediction
```

---

```
benchmark_models.py
```

Compare

- Logistic Regression
- Linear SVM
- XGBoost
- Random Forest
- MLP

---

```
cross_validation.py
```

Perform

- Stratified K-Fold
- Recording-level validation

---

## Deployment

```
inference.py
```

Inference on unseen recordings.

---

```
mobile_validation.py
```

Evaluate

- phone recordings
- microphone recordings
- external datasets

---

# Final Project Structure

```
HeartSoundResearch
│
├── preprocessing
│   ├── preprocess_supcon.py
│   ├── audio_preprocessing.py
│   ├── segmentation.py
│   ├── dataset_merger.py
│   ├── quality_assessment.py
│   └── augmentation.py
│
├── models
│   ├── model.py
│   ├── stage1_unsupervised.py
│   ├── run_supcon.py
│   ├── embedding_pooling.py
│   └── confidence_estimation.py
│
├── evaluation
│   ├── train_classifier.py
│   ├── benchmark_models.py
│   ├── recording_inference.py
│   ├── embedding_evaluation.py
│   ├── cross_validation.py
│   └── explainability.py
│
├── deployment
│   ├── inference.py
│   └── mobile_validation.py
│
└── processed_supcon
```

---

# Research Contributions

Compared to the original repositories, the new project aims to contribute:

- Unified preprocessing pipeline
- Improved embedding learning
- Enhanced data augmentation
- Signal quality assessment
- Confidence estimation
- Explainable predictions
- Recording-level inference
- Benchmarking multiple classifiers
- Cross-validation evaluation
- Real-world phone recording validation

These additions extend the original repositories beyond basic self-supervised representation learning into a more comprehensive and clinically applicable heart sound classification framework.
