# Heart Sound Classification Pipeline
## Normal vs Abnormal — Full Technical Walkthrough

---

## Overview

A **3-stage self-supervised learning pipeline** for classifying heart sounds as **Normal (0)** or **Abnormal (1)** using raw PCG `.wav` recordings.

```
Raw .wav files
    ↓  Stage 0  preprocess_supcon.py
Cleaned numpy arrays
    ↓  Stage 1  stage1_unsupervised.py   (SimCLR — no labels)
Pretrained Encoder backbone
    ↓  Stage 2  run_supcon.py            (SupCon — with labels)
Fine-tuned Encoder + Embeddings
    ↓  Stage 3  train_classifier.py      (Linear probe)
Accuracy / F1 / AUC / Sensitivity / Specificity
```

---

## Files

| File | Role |
|---|---|
| `model.py` | Shared encoder + projection head (imported by Stages 1 & 2) |
| `preprocess_supcon.py` | Stage 0: raw WAV → cleaned numpy arrays |
| `stage1_unsupervised.py` | Stage 1: unsupervised SimCLR pretraining |
| `run_supcon.py` | Stage 2: supervised SupCon fine-tuning |
| `train_classifier.py` | Stage 3: linear probe evaluation |
| `Makefile` | Orchestrates the full pipeline |

---

## Stage 0 — Preprocessing (`preprocess_supcon.py`)

### Goal
Convert raw heterogeneous `.wav` files into clean fixed-format numpy arrays.

### Input — Two Datasets

**Dataset 1** — `E:/training/`
```
E:/training/
  training-a/
    a0001.wav
    a0002.wav
    reference.csv    ← "a0001,-1" = Normal, "a0001,1" = Abnormal
  training-b/ ... (b through f)
```

**Dataset 2** — `E:/HeartWave_dataset_raw/`
```
E:/HeartWave_dataset_raw/
  Normal/
    normal_001.wav ...
  Abnormal/
    abnormal_001.wav ...
```
Labels from folder name: `Normal/` → 0, `Abnormal/` → 1.

### Processing Per File (parallelized with `joblib`)

```
.wav file
  ↓ soundfile.read()       → float32, native sample rate (e.g. 8000/22050/44100 Hz)
  ↓ stereo→mono            → x.mean(axis=1) if stereo
  ↓ resampy.resample()     → 1000 Hz (skipped if already 1000 Hz)
  ↓ Butterworth bandpass   → 25–400 Hz, order 3, sosfiltfilt
  ↓ Robust normalize       → (x − median) / (MAD + 1e-8)
  → float32 array @ 1000 Hz, variable length
```

**Why 1000 Hz?** Heart sounds (S1, S2, murmurs) are 25–400 Hz. 1000 Hz gives 2.5× oversampling above the highest frequency of interest — sufficient, and fast to process.

**Why 25–400 Hz bandpass?** Removes DC drift (<25 Hz) and high-freq noise (>400 Hz) while preserving all clinically relevant content.

**Why MAD normalization?** PCG recordings have amplitude outlier artifacts (clicks, bumps). MAD (Median Absolute Deviation) is resistant to these outliers; mean/std is not.

### Output
```
processed_supcon/
  all_signals.npy    ← object array shape (N,), each element is float32 of variable length
  all_labels.npy     ← int64 array shape (N,),  0=Normal, 1=Abnormal
  all_filenames.npy  ← str   array shape (N,),  original filenames
```

**Example (N=3000 recordings):**
- `all_signals[0]` might be shape `(8000,)` = 8 seconds
- `all_signals[1]` might be shape `(30000,)` = 30 seconds
- `all_labels` = `[0, 0, 1, 0, 1, 1, ...]`

---

## The Shared Model (`model.py`)

### `TS2VecEncoder` — Dilated Causal CNN

```
Input:  (B, T, 1)         B=batch, T=5000 timesteps, 1 channel

  permute(0,2,1) → (B, 1, T)
  input_proj: Conv1d(1→128, k=1) → (B, 128, T)

  Block 0: dilation=1    receptive field =   3 samples =   3 ms
  Block 1: dilation=2    receptive field =   5 samples =   5 ms
  Block 2: dilation=4    receptive field =   9 samples =   9 ms
  Block 3: dilation=8    receptive field =  17 samples =  17 ms
  Block 4: dilation=16   receptive field =  33 samples =  33 ms
  Block 5: dilation=32   receptive field =  65 samples =  65 ms
  Block 6: dilation=64   receptive field = 129 samples = 129 ms
  Block 7: dilation=128  receptive field = 257 samples = 257 ms
  → (B, 128, T)

  output_norm: GroupNorm(8, 128)
  output_proj: Conv1d(128→128, k=1)
  → (B, 128, T)

  mean(dim=-1)  ← temporal mean pooling
Output: (B, 128)          128-dimensional embedding per window
```

**Total receptive field:** `1 + 2*(1+2+4+8+16+32+64+128) = 511 samples = 511 ms` — enough to capture a full S1-S2-diastole cycle at normal resting heart rates.

### `_DilatedResBlock` — Each Block

```
Input x: (B, 128, T)
  GroupNorm(8, 128)              ← normalize across channel groups
  F.pad(x, (causal_pad, 0))     ← left-pad only → causal, no future leakage
  Conv1d(128→128, k=3, d=d)     ← dilated convolution
  SiLU()                        ← smooth activation
  Dropout(0.1)
  + residual (original x)
Output: (B, 128, T)             ← same shape (causal padding preserves length)
```

**Why GroupNorm?** InstanceNorm normalizes each (channel, sample) pair independently. If a channel is near-constant (common after time-masking augmentation), variance≈0 → NaN in FP16. GroupNorm normalizes across groups of channels, so variance is always nonzero.

### `ProjectionHead` — Training Only

```
Input:  (B, 128)
  Linear(128→128) → BatchNorm1d → ReLU → Linear(128→64)
Output: (B, 64)   ← used only for contrastive loss computation
```

**Critical:** Used **only during loss computation**. For Stage 3 embeddings we use the raw encoder output `(B, 128)`. This is the SimCLR/SupCon best practice — the projection head discards information useful for downstream tasks.

---

## Stage 1 — Unsupervised Pretraining (`stage1_unsupervised.py`)

### Goal
Teach the encoder to produce similar representations for different augmented views of the **same recording** — without any labels. This gives the encoder a general understanding of heart sound structure.

### What Data is Used
**ALL N recordings** from `all_signals.npy`. Labels are completely ignored.

### Windowing — Random Window Per Recording

Each recording yields **one randomly positioned 5-second window per epoch**:

```
Recording i: float32 of length L_i (e.g. 23,400 samples = 23.4 s)

win_size = 5 × 1000 = 5000 samples

start = randint(0, L_i − 5000)
window = recording_i[start : start + 5000]    shape: (5000,)
→ unsqueeze(-1) → (5000, 1)
```

- **Why random?** Each epoch draws a different segment → effectively data augmentation across epochs. A 30-second recording gives 30 different 5-second windows across 30 epochs.
- **Short recordings** (<5000 samples): zero-padded to 5000 on the right.

The DataLoader collects B=64 windows into a batch: `(64, 5000, 1)`.

### Augmentation — Two Independent Views

`augment_batch()` is called **twice independently** on the same batch:

```
v1 = augment_batch(x)   ← random augmentation #1
v2 = augment_batch(x)   ← different random augmentation #2 (independent)
```

Each call applies **three operations in sequence**:

| Op | What it does | Why |
|---|---|---|
| Gaussian noise `× 0.01` | Adds small random noise to every sample | Simulates sensor noise / microphone variation |
| Time mask (500 ms) | Zeros a random 500-sample consecutive segment | Simulates artifacts, electrode dropout |
| Amplitude scale `∈ [0.8, 1.2]` | Multiplies entire signal by random scalar | Simulates microphone gain variation |

Guard: if `T ≤ 500`, time mask is **skipped** (avoids `randint(0, 0)` crash).

### NT-Xent Loss (SimCLR)

With B=64:
- `z1, z2`: shape `(64, 64)` — L2-normalized projections of v1, v2

```
z = cat([z1, z2])   → (128, 64)

sim[i,j] = dot(z[i], z[j]) / 0.07     → (128, 128)   cosine sim / temperature

diagonal masked to −∞

targets = [64, 65, ..., 127, 0, 1, ..., 63]
          ↑ each sample's positive is its pair in the other view

loss = CrossEntropy(sim, targets)
```

**Intuition:** For sample `i` from view 1, the model must identify sample `i+64` (same recording, different augmentation) from among all 127 other samples. When this is minimized, same-recording views cluster together, different recordings push apart.

### Training Config

| Param | Value |
|---|---|
| Batch size | 64 |
| Temperature | 0.07 |
| Optimizer | AdamW lr=3e-4, wd=1e-4 |
| LR schedule | Epoch 1–2: linear warmup; epoch 3–30: cosine decay |
| Gradient clip | 1.0 |
| AMP | float16 + GradScaler |
| NaN guard | Skip batch if loss is non-finite |

### Output
```
processed_supcon/
  ts2vec_unsupervised_backbone.pt       ← encoder weights, epoch 30
  ts2vec_unsupervised_backbone_best.pt  ← encoder weights, best loss epoch
```
Projection head is **discarded**. Only encoder weights are saved.

---

## Stage 2 — Supervised SupCon Fine-tuning (`run_supcon.py`)

### Goal
Use class labels (Normal=0, Abnormal=1) to organize the embedding space so Normal windows cluster together and Abnormal windows cluster together, as far apart as possible.

### Train/Test Split — Recording Level

```python
# Split 3000 recordings → 2400 train, 600 test (stratified by class)
train_idx, test_idx = train_test_split(
    arange(N), test_size=0.2, stratify=labels, random_state=42
)
```

> **No window-level split.** If recording #42 is in test, ALL windows from recording #42 are in test. Window-level splits allow the model to memorize specific recordings and inflate accuracy metrics.

### Windowing — Systematic Sliding Windows

Unlike Stage 1 (random window), Stage 2 uses **overlapping sliding windows** to maximize training data:

```
win_size = 5000  (5 s)
hop_size = 2500  (2.5 s, 50% overlap)

Example: recording of 23,400 samples
  Window 0: [0    : 5000 ]   label = parent label
  Window 1: [2500 : 7500 ]   label = parent label
  Window 2: [5000 : 10000]   label = parent label
  Window 3: [7500 : 12500]   label = parent label
  Window 4: [10000: 15000]   label = parent label
  Window 5: [12500: 17500]   label = parent label
  Window 6: [15000: 20000]   label = parent label
  Window 7: [17500: 22500]   label = parent label
  → 8 windows from this one recording
```

Result stored as tensors:
```
x_train: (N_train_wins, 5000, 1)   float32
y_train: (N_train_wins,)            int64  {0, 1}
```

### Handling Class Imbalance — WeightedRandomSampler

```python
counts = bincount(y_train)            # e.g. [7000 Normal, 2600 Abnormal]
weights = 1.0 / counts[y_train]
# Normal window weight:   1/7000 ≈ 0.000143
# Abnormal window weight: 1/2600 ≈ 0.000385

sampler = WeightedRandomSampler(weights, num_samples=len(y_train))
```

Each batch of 64 will contain approximately **32 Normal + 32 Abnormal** windows.

### Augmentation (Stage 2)

Two different augmentation strategies (simpler than Stage 1):
- **View 1 `augment_view1`:** Gaussian noise only (`× 0.01`)
- **View 2 `augment_view2`:** Time masking only (500 ms zeroed, with guard)

### Forward Pass — Single Efficient Pass for Both Views

```python
views  = cat([v1, v2], dim=0)      → (128, 5000, 1)
labels = cat([y, y],   dim=0)      → (128,)

h = encoder(views)                 → (128, 128)   encoder output
z = projector(h)                   → (128, 64)    projected

loss = supcon_loss(z, labels)
```

### Supervised Contrastive Loss (SupCon)

```
z: (128, 64)  L2-normalized (done inside loss function)

sim[i,j] = dot(z[i], z[j]) / 0.07

diagonal → −∞

pos_mask[i,j] = 1   if labels[i] == labels[j]  AND  i ≠ j
              = 0   otherwise

log_prob = log_softmax(sim, dim=1)   ← stable, handles −∞ correctly

# Per anchor loss
num_pos[i] = sum of pos_mask[i,:]    (number of positives for anchor i)
loss_i     = −sum(pos_mask[i,:] × log_prob[i,:]) / num_pos[i]

# Final loss (only anchors that have ≥1 positive)
loss = mean over valid anchors of loss_i
```

**Key difference from Stage 1 NT-Xent:** In NT-Xent, each sample has exactly **1 positive** (its augmented pair). In SupCon, each sample has **many positives** — all windows of the same class in the batch (both augmented views). With B=64 and balanced sampling, each Normal anchor has ~63 positive pairs (32 Normal originals × 2 views − 1 self). This is a much richer training signal.

### Training Config

| Param | Value |
|---|---|
| Batch size | 64 (128 with both views combined) |
| Temperature | 0.07 |
| Optimizer | AdamW lr=3e-4, wd=1e-4 |
| LR schedule | 2-epoch linear warmup + cosine decay |
| Gradient clip | 1.0 |
| Drop last | True (ensures full batches for BatchNorm in projector) |

### Embedding Extraction (end of Stage 2)

After training, encoder is set to `eval()` and all windows are passed through **without augmentation** and **without the projection head**:

```python
encoder.eval()
with torch.no_grad(), autocast('cuda'):
    h = encoder(batch_x)   → (B, 128)   raw encoder output
```

These 128-dim vectors are saved for Stage 3.

### Output
```
processed_supcon/
  ts2vec_supcon_final.pt     ← fine-tuned encoder, epoch 30
  ts2vec_supcon_best.pt      ← fine-tuned encoder, best loss epoch
  train_embeddings.npy       ← (N_train_wins, 128) float32
  train_labels.npy           ← (N_train_wins,)     int64
  test_embeddings.npy        ← (N_test_wins,  128) float32
  test_labels.npy            ← (N_test_wins,  128) int64
```

---

## Stage 3 — Downstream Classifier (`train_classifier.py`)

### Goal
Evaluate embedding quality with a simple **linear probe** — the gold-standard benchmark for self-supervised representations.

### Input
```
train_embeddings.npy   (N_train_wins, 128)
test_embeddings.npy    (N_test_wins,  128)
```
Split is still at **recording level** — no leakage.

### Classifier

```
StandardScaler()              ← zero-mean, unit-variance per feature dim
LogisticRegression(
  class_weight='balanced',    ← corrects remaining imbalance
  max_iter=2000,
  solver='lbfgs',
  C=1.0
)
```

### Metrics

| Metric | Formula | What it Means |
|---|---|---|
| Accuracy | (TP+TN)/(total) | Overall correctness |
| F1-Macro | mean(F1 per class) | Balanced, handles imbalance |
| ROC-AUC | area under ROC | Discrimination across thresholds |
| **Sensitivity** | TP/(TP+FN) | Of all sick patients, how many caught? |
| **Specificity** | TN/(TN+FP) | Of all healthy patients, how many cleared? |

**Target:** AUC > 0.85, Sensitivity > 0.80 (missing sick patients is dangerous).

---

## Complete Data & Tensor Flow

```
RAW .wav files  (variable SR, variable length, stereo/mono)
    ↓ resample + bandpass + normalize
all_signals.npy   object (N,)      variable-length float32 @ 1000 Hz
all_labels.npy    int64  (N,)      0 or 1

STAGE 1  (no labels used)
  Dataset __getitem__:  random window → (5000, 1)
  DataLoader batch:     (64, 5000, 1)
  augment ×2:           (64, 5000, 1) → v1, v2
  encoder(v1):          (64, 128)
  projector(v1):        (64, 64)
  cat([z1,z2]):         (128, 64)
  NT-Xent loss:         scalar
  Saves:                encoder weights only

STAGE 2  (labels used)
  train/test split:     recording level, 80/20, stratified
  sliding windows:      win=5000, hop=2500, 50% overlap
  x_train:              (N_wins, 5000, 1)
  y_train:              (N_wins,)
  batch after sampler:  (64, 5000, 1) + (64,) labels, balanced
  cat views:            (128, 5000, 1) + (128,) labels
  encoder:              (128, 128)
  projector:            (128, 64)
  SupCon loss:          scalar
  embedding extraction: (N_wins, 128) — no projection
  Saves:                encoder weights + train/test embeddings

STAGE 3
  X_train:              (N_train_wins, 128)
  X_test:               (N_test_wins,  128)
  classifier:           StandardScaler → LogisticRegression
  Output:               Accuracy, F1, AUC, Sensitivity, Specificity
```

---

## How to Run

```powershell
# Full pipeline from scratch
python preprocess_supcon.py
python stage1_unsupervised.py
python run_supcon.py
python train_classifier.py

# Skip preprocessing (data already in processed_supcon/)
python stage1_unsupervised.py
python run_supcon.py
python train_classifier.py

# Only re-run fine-tuning + evaluation (backbone already trained)
python run_supcon.py
python train_classifier.py

# Only re-run evaluation (embeddings already extracted)
python train_classifier.py
```
