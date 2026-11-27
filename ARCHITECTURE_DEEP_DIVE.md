# HeartSound-JEPA Architecture Deep Dive & Technical Blueprint

## 1. End-to-End System Pipeline

```
                                  HEARTSOUND-JEPA PIPELINE
                                  ========================

[ Raw PCG Audio ]  (Variable Length .wav, e.g. 2000 Hz)
        │
        ▼  Phase 1: Preprocessing & Windowing
┌────────────────────────────────────────────────────────────────────────┐
│ 1. Resample to 1000 Hz (C-native soundfile + scipy resample_poly)      │
│ 2. SOS 4th-Order Butterworth Bandpass Filter (25 - 400 Hz)             │
│ 3. Robust Median Absolute Deviation (MAD) Normalization                │
│ 4. Window Segmentation: 5.0s Window Length / 2.5s Hop (50% overlap)    │
│ 5. Log-Mel Spectrogram Transformation: 128 Mel Bins -> (128 x 79)      │
└────────────────────────────────────────────────────────────────────────┘
        │
        ▼  Phase 2: JEPA Backbone Encoding
┌────────────────────────────────────────────────────────────────────────┐
│ 1. 2D Patch Embedding: Patch Size (16, 8) -> Token Dimension D = 768   │
│ 2. Masking Module: Audio-JEPA Multi-Block Masking (50% Mask Ratio)     │
│ 3. Pre-LN Transformer Context Encoder (12 Layers, 12 Heads)            │
│    ├── Independent LayerNorms per Layer (layer_norms[0..11])           │
│    └── Learnable Softmax Multi-Layer Fusion: Sum(Softmax(alpha_k)*H_k) │
│ 4. Target Encoder: Exponential Moving Average (decay 0.996 -> 1.0)     │
│ 5. Predictor Transformer: 4 Layers, 8 Heads, Hidden Dim 512, Dropout 0.1│
└────────────────────────────────────────────────────────────────────────┘
        │
        ▼  Phase 3: Representation Pooling & Window Aggregation
┌────────────────────────────────────────────────────────────────────────┐
│ 1. Intra-Window Token Pooling: Statistical (Mean + Max + Std) -> 2304D │
│ 2. Inter-Window Aggregation:                                           │
│    ├── Gated-Attention MIL Pooling: a_w = Softmax(w^T(tanh(Vh)*sig(Uh)))│
│    │   h_MIL = Sum(a_w * h_w)                                   (4608D)│
│    ├── Top-K Peak Window Pooling: mean(TopK(h_w, K=3))          (4608D)│
│    └── Output Recording Vector: [ h_MIL || h_TopK ]             (9216D)│
└────────────────────────────────────────────────────────────────────────┘
        │
        ▼  Phase 4: Stage 5 Calibrated Deep-Ensemble Probe
┌────────────────────────────────────────────────────────────────────────┐
│ 1. Zero-Leakage Pipeline: StandardScaler + L2 Normalizer fit per fold  │
│ 2. 5-Fold Stratified Cross-Validation on Development Split (N = 2754)  │
│ 3. Deep Non-Linear Neural Probe: 512D -> 256D with BatchNorm & GELU    │
│ 4. Regularized Logistic Regression Probe: C = 0.005, Class-Balanced    │
│ 5. Optimal Out-Of-Fold Blend: 90% Neural Probe + 10% Logistic Reg      │
│ 6. Out-Of-Fold Calibrated Operational Regimes:                         │
│    ├── Mode 1: Standard Default Operating Point (θ = 0.50) -> 0.9526 AUC│
│    ├── Mode 2: OOF-Calibrated Balanced Point (θ = 0.56) -> 70.5% Prec  │
│    ├── Mode 3: OOF-Calibrated Youden Diagnostic (θ = 0.36) -> 89.9% Sens│
│    └── Mode 4: OOF-Calibrated High-Precision Point (θ = 0.75) -> 81.4% P│
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Phase 1: Signal Preprocessing & Windowing Engine

### 1.1 Resampling & Acoustic Filtering ([`preprocessing/filters.py`](file:///m:/5)%20SIDx/2/Repos/HeartSound-JEPA/preprocessing/filters.py) & [`preprocessing/audio_loader.py`](file:///m:/5)%20SIDx/2/Repos/HeartSound-JEPA/preprocessing/audio_loader.py))
- **Resampling**: Input PCG signals are resampled from heterogeneous rates ($2000\text{ Hz} \rightarrow 1000\text{ Hz}$) using `scipy.signal.resample_poly` for exact, artifact-free anti-aliasing.
- **Butterworth Bandpass SOS Filter**: Applies a 4th-order Butterworth filter in Second-Order Sections (SOS) with passband $25\text{ Hz} - 400\text{ Hz}$.
  - $25\text{ Hz}$ cutoff suppresses low-frequency breathing artifacts and baseline wander.
  - $400\text{ Hz}$ cutoff removes high-frequency muscle noise and ambient acoustic interference while retaining critical heart sound harmonics ($S_1, S_2, S_3, S_4$) and cardiac murmurs.

### 1.2 Robust MAD Normalization ([`preprocessing/normalization.py`](file:///m:/5)%20SIDx/2/Repos/HeartSound-JEPA/preprocessing/normalization.py))
Standard Z-score normalization is vulnerable to transient high-amplitude friction spikes. HeartSound-JEPA employs Median Absolute Deviation (MAD) normalization:
$$\text{MAD} = \text{median}(|x - \text{median}(x)|)$$
$$x_{\text{norm}} = \frac{x - \text{median}(x)}{\text{MAD} + \epsilon}$$

### 1.3 Window Segmentation & Spectrogram Extraction ([`datasets/heart_sound_dataset.py`](file:///m:/5)%20SIDx/2/Repos/HeartSound-JEPA/datasets/heart_sound_dataset.py) & [`preprocessing/spectrogram.py`](file:///m:/5)%20SIDx/2/Repos/HeartSound-JEPA/preprocessing/spectrogram.py))
- **Segmentation**: Signals are segmented into $5.0\text{s}$ windows ($5000$ samples at $1000\text{ Hz}$) with a $2.5\text{s}$ stride ($50\%$ overlap).
- **Log-Mel Spectrogram**: Converts each window into a 2D time-frequency representation with $128$ Mel frequency bins and $79$ time steps (hop length $=64$, $n_{\text{fft}} = 1024$), yielding shape $(1, 128, 79)$.

---

## 3. Phase 2: JEPA Backbone & Multi-Layer Feature Fusion

### 2.1 Patch Embedding & Tokenization ([`models/patch_embedding.py`](file:///m:/5)%20SIDx/2/Repos/HeartSound-JEPA/models/patch_embedding.py))
- Non-overlapping 2D convolution with patch size $P_f = 16, P_t = 8$ projects Log-Mel spectrograms into token sequences of dimension $D = 768$:
  $$N_{\text{patches}} = \left(\frac{128}{16}\right) \times \left(\frac{79}{8}\right) = 8 \times 10 = 80 \text{ patches}$$

### 2.2 Un-shared LayerNorms & Multi-Layer Fusion ([`models/encoder.py`](file:///m:/5)%20SIDx/2/Repos/HeartSound-JEPA/models/encoder.py))
Standard ViTs share a single `LayerNorm` across all layers, distorting intermediate feature distributions. `AudioJEPAEncoder` implements:
1. **Independent LayerNorms**: `self.layer_norms[i]` normalizes Layer $i$ hidden states ($h_i$) independently.
2. **Softmax-Weighted Layer Fusion**:
   $$\mathbf{w} = \text{softmax}(\boldsymbol{\alpha}), \quad \text{where } \boldsymbol{\alpha} \in \mathbb{R}^{K}$$
   $$\mathbf{H}_{\text{fused}} = \sum_{k=1}^{K} w_k \cdot \text{LayerNorm}_k(\mathbf{h}_{L - K + k})$$
   This dynamic weighted combination preserves multi-scale representations (acoustic transients vs contextual rhythms) without inflating feature dimension.

### 2.3 Predictor Network & Momentum EMA Target Encoder ([`models/predictor.py`](file:///m:/5)%20SIDx/2/Repos/HeartSound-JEPA/models/predictor.py) & [`training/ema.py`](file:///m:/5)%20SIDx/2/Repos/HeartSound-JEPA/training/ema.py))
- **Predictor**: 4-layer transformer with hidden dimension $512$, $8$ attention heads, and dropout $0.1$.
- **Target Encoder**: Updated via exponential moving average (EMA) with decay progressing from $0.996$ to $1.0$:
  $$\theta_{\text{target}} \leftarrow \tau \theta_{\text{target}} + (1 - \tau) \theta_{\text{context}}$$

---

## 4. Phase 3: Representation Pooling & Window Aggregation

### 3.1 Statistical Token Pooling ([`models/pooling.py`](file:///m:/5)%20SIDx/2/Repos/HeartSound-JEPA/models/pooling.py))
Within each window, patch tokens $\mathbf{X} \in \mathbb{R}^{N \times D}$ are aggregated via `StatisticalPooling`:
$$\mathbf{h}_{\text{win}} = [\text{Mean}(\mathbf{X}) \parallel \text{Max}(\mathbf{X}) \parallel \text{Std}(\mathbf{X})] \in \mathbb{R}^{3D}$$

### 3.2 Gated Attention MIL & Top-$K$ Peak Window Aggregation ([`evaluation/extract_embeddings.py`](file:///m:/5)%20SIDx/2/Repos/HeartSound-JEPA/evaluation/extract_embeddings.py))
To aggregate window vectors $\{\mathbf{h}_w\}_{w=1}^W$ into a recording vector without diluting localized pathological events:
1. **Gated Attention MIL**:
   $$a_w = \frac{\exp\left(\mathbf{w}_a^T (\tanh(\mathbf{V} \mathbf{h}_w) \odot \sigma(\mathbf{U} \mathbf{h}_w))\right)}{\sum_{j=1}^W \exp\left(\mathbf{w}_a^T (\tanh(\mathbf{V} \mathbf{h}_j) \odot \sigma(\mathbf{U} \mathbf{h}_j))\right)}$$
   $$\mathbf{h}_{\text{MIL}} = \sum_{w=1}^W a_w \mathbf{h}_w \in \mathbb{R}^{4608}$$
2. **Top-$K$ Peak Feature Pooling**:
   $$\mathbf{h}_{\text{TopK}} = \text{Mean}(\text{TopK}(\{\mathbf{h}_w\}_{w=1}^W, k=\min(3, W))) \in \mathbb{R}^{4608}$$
3. **Composite Recording Representation**:
   $$\mathbf{h}_{\text{rec}} = [\mathbf{h}_{\text{MIL}} \parallel \mathbf{h}_{\text{TopK}}] \in \mathbb{R}^{9216}$$

---

## 5. Phase 4: Stage 5 Calibrated Deep-Ensemble Probe & Thresholding

### 5.1 Zero-Leakage Cross-Validation Pipeline ([`evaluation/linear_probe.py`](file:///m:/5)%20SIDx/2/Repos/HeartSound-JEPA/evaluation/linear_probe.py))
The downstream probe evaluates the $9216\text{D}$ recording vectors through a strict 5-fold cross-validation scheme:
1. **Fold Isolation**: `StandardScaler` and `Normalizer(norm='l2')` are fitted exclusively on the training fold slice and applied to the validation fold and held-out test set.
2. **Deep Non-Linear Neural Probe**:
   $$\mathbf{z}_1 = \text{Dropout}_{0.3}(\text{GELU}(\text{BatchNorm}(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1))), \quad \mathbf{W}_1 \in \mathbb{R}^{512 \times 9216}$$
   $$\mathbf{z}_2 = \text{Dropout}_{0.15}(\text{GELU}(\text{BatchNorm}(\mathbf{W}_2 \mathbf{z}_1 + \mathbf{b}_2))), \quad \mathbf{W}_2 \in \mathbb{R}^{256 \times 512}$$
   $$\hat{y}_{\text{neural}} = \sigma(\mathbf{w}_3^T \mathbf{z}_2 + b_3)$$
3. **Calibrated Ensemble Output**:
   $$P(\text{Abnormal}) = 0.90 \cdot P_{\text{neural}}(\text{Abnormal}) + 0.10 \cdot P_{\text{LR}}(\text{Abnormal})$$

### 5.2 Out-Of-Fold Calibrated Operational Regimes
Decision boundaries are tuned strictly on development Out-Of-Fold (OOF) predictions:
1. **Mode 1: Standard Operating Point ($\theta = 0.50$)**:
   - **ROC-AUC: 0.9526** | **Accuracy: 88.89%** | **Sensitivity: 82.83%** | **Specificity: 90.44%** | **Precision: 68.91%** | **Macro-F1: 0.8403**
2. **Mode 2: OOF-Calibrated Balanced Point ($\theta = 0.56$)**:
   - **ROC-AUC: 0.9526** | **Accuracy: 89.09%** | **Sensitivity: 79.80%** | **Specificity: 91.47%** | **Precision: 70.54%** | **Macro-F1: 0.8396**
3. **Mode 3: OOF-Calibrated Youden Diagnostic Point ($\theta = 0.36$)**:
   - **ROC-AUC: 0.9526** | **Accuracy: 86.83%** | **Sensitivity: 89.90%** (only 10 missed cases) | **Specificity: 86.05%** | **Balanced Acc: 87.97%**
4. **Mode 4: OOF-Calibrated High-Precision Triage Point ($\theta = 0.75$)**:
   - **ROC-AUC: 0.9526** | **Accuracy: 90.74%** | **Specificity: 95.87%** | **Precision: 81.40%** | **Macro-F1: 0.8498**
