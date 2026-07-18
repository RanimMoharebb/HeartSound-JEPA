# Heart Sound Classification using Audio-JEPA
## System Architecture & Implementation Plan

This document describes the proposed heart sound classification framework developed by integrating the preprocessing pipeline from the Medical Heart Sound Classification project with the temporal representation learning backbone from the TS2Vec Heart Sound project, while replacing the original contrastive learning framework with a modern Audio-JEPA self-supervised learning approach.

---

# Project Goal

The objective is to build a robust heart sound classification system capable of learning meaningful cardiac representations from large collections of unlabeled phonocardiogram (PCG) recordings.

The proposed framework consists of three stages:

1. Heart sound preprocessing
2. Audio-JEPA self-supervised pretraining
3. Supervised fine-tuning for heart sound classification

---

# Overall Pipeline

```text
Raw PCG Recordings
        │
        ▼
Heart Sound Preprocessing
        │
        ├── Band-pass Filtering
        ├── Resampling
        ├── Normalization
        ├── Segmentation
        └── Mel Spectrogram Generation
        │
        ▼
Mel Spectrogram Dataset
        │
        ▼
Stage 1
Audio-JEPA Pretraining
        │
        ├── Random Patch Masking
        ├── Context Encoder
        ├── EMA Target Encoder
        ├── Predictor
        └── Latent Prediction Loss
        │
        ▼
Pretrained Encoder
        │
        ▼
Stage 2
Supervised Fine-Tuning
        │
        ├── Classification Head
        ├── Cross-Entropy Loss
        └── Heart Sound Classification
        │
        ▼
Prediction
        │
        ▼
Explainability (Grad-CAM)
```

---

# Heart Sound Preprocessing

The preprocessing stage combines the robust signal processing pipeline developed in the Medical Heart Sound Classification repository.

## Pipeline

```text
Raw PCG
    │
    ▼
Band-pass Filtering
    │
    ▼
Noise Reduction
    │
    ▼
Normalization
    │
    ▼
Segmentation
    │
    ▼
Fixed-Length Samples
    │
    ▼
Mel Spectrogram Generation
```

---

## Main Components

```
audio_preprocessing.py

preprocess_pipeline.py

segmentation.py

preprocess_pcg.py
```

---

## Responsibilities

- Reading PCG recordings
- Signal denoising
- Band-pass filtering
- Normalization
- Heart cycle segmentation
- Fixed-length sample generation
- Mel spectrogram conversion

---

# Audio-JEPA Self-Supervised Learning

Instead of contrastive learning, the proposed framework adopts Audio-JEPA for representation learning.

The model predicts latent representations of masked regions rather than reconstructing the original signal.

---

## Pipeline

```text
Mel Spectrogram
        │
        ▼
Random Patch Masking
        │
   ┌────┴────┐
   │         │
   ▼         ▼
Visible     Full
Patches   Spectrogram
   │         │
   ▼         ▼
Context   EMA Target
Encoder    Encoder
   │         │
   ▼         ▼
Predictor Target Embedding
      │       │
      └──┬────┘
         ▼
Latent Prediction Loss
         │
         ▼
Pretrained Encoder
```

---

## Main Components

```
Context Encoder

EMA Target Encoder

Predictor

Latent Prediction Loss
```

---

## Training Objective

The network minimizes the L2 distance between

- Predicted latent representation
- Target latent representation

instead of reconstructing the input spectrogram.

---

# Fine-Tuning

After self-supervised learning,

- the Predictor is discarded
- the EMA Target Encoder is discarded

Only the pretrained encoder is retained.

A lightweight classification head is attached for supervised learning.

---

## Pipeline

```text
Pretrained Encoder
        │
        ▼
Classification Head
        │
        ▼
Normal / Abnormal
```

---

# Explainability

To improve model interpretability, Grad-CAM is incorporated during evaluation.

The generated heatmaps highlight the spectrogram regions that contribute most to the final prediction.

---

# Components Reused

## From the Medical Heart Sound Classification Project

```
audio_preprocessing.py

preprocess_pipeline.py

segmentation.py

preprocess_pcg.py
```

The preprocessing pipeline is reused with minor modifications to generate Mel spectrograms suitable for Audio-JEPA training.

---

## From the TS2Vec Heart Sound Project

```
model.py
```

Only the temporal encoder architecture is retained.

The original contrastive learning framework, projection head, and training strategy are completely replaced by Audio-JEPA.

---

# New Modules

## Data Processing

```
mel_spectrogram.py
```

Generate Mel spectrograms for Audio-JEPA training.

---

```
dataset_builder.py
```

Prepare unlabeled and labeled datasets for self-supervised and supervised stages.

---

```
augmentation.py
```

Audio augmentations including

- Time masking
- Frequency masking
- Time shifting
- Gaussian noise
- Random cropping

---

# Audio-JEPA

```
context_encoder.py
```

Processes visible spectrogram patches.

---

```
target_encoder.py
```

EMA-updated encoder producing target embeddings.

---

```
predictor.py
```

Predicts latent representations of masked patches.

---

```
mask_generator.py
```

Generates random masking patterns for Audio-JEPA.

---

```
jepa_loss.py
```

Computes latent prediction loss.

---

```
pretrain.py
```

Complete Audio-JEPA pretraining pipeline.

---

# Classification

```
classifier.py
```

Fine-tunes the pretrained encoder.

---

```
train_classifier.py
```

Supervised training using labeled PCG recordings.

---

```
inference.py
```

Inference using only the pretrained encoder and classifier.

---

# Explainability

```
gradcam.py
```

Generate Grad-CAM heatmaps for spectrogram visualization.

---

# Evaluation

```
evaluation.py
```

Compute

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Sensitivity
- Specificity

---

# Final Project Structure

```text
HeartSoundResearch
│
├── preprocessing
│   ├── audio_preprocessing.py
│   ├── preprocess_pipeline.py
│   ├── segmentation.py
│   ├── preprocess_pcg.py
│   ├── mel_spectrogram.py
│   ├── augmentation.py
│   └── dataset_builder.py
│
├── models
│   ├── model.py
│   ├── context_encoder.py
│   ├── target_encoder.py
│   ├── predictor.py
│   ├── mask_generator.py
│   └── jepa_loss.py
│
├── training
│   ├── pretrain.py
│   ├── classifier.py
│   ├── train_classifier.py
│   └── inference.py
│
├── explainability
│   └── gradcam.py
│
├── evaluation
│   └── evaluation.py
│
└── datasets
```

---

# Research Contributions

Compared to previous heart sound classification approaches, the proposed framework introduces:

- Audio-JEPA self-supervised learning
- Learning from unlabeled PCG recordings
- Latent representation prediction instead of signal reconstruction
- No contrastive learning or negative sample pairs
- TS2Vec-based temporal encoder within the Audio-JEPA framework
- Mel spectrogram-based cardiac representation learning
- End-to-end fine-tuning for heart sound classification
- Grad-CAM explainability for model interpretation
- Robust transfer learning from self-supervised pretraining

The proposed architecture provides a scalable and modern foundation for heart sound analysis while reducing dependence on large labeled datasets and improving representation quality through predictive self-supervised learning.
