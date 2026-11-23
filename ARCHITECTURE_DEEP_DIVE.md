# HeartSound-JEPA Architecture Deep Dive & Technical Blueprint

## 1. End-to-End System Pipeline

```
                                  HEARTSOUND-JEPA PIPELINE
                                  ========================

[ Raw PCG Audio ]  (Variable Length .wav, 2000 Hz)
        │
        ▼  Phase 1: Preprocessing & Windowing
┌────────────────────────────────────────────────────────────────────────┐
│ 1. Resample to 1000 Hz                                                 │
│ 2. SOS 4th-Order Butterworth Bandpass Filter (25 - 400 Hz)              │
│ 3. Robust Median Absolute Deviation (MAD) Normalization                │
│ 4. Window Segmentation: 5.0s Window Length / 2.5s Hop Overlap         │
│ 5. Log-Mel Spectrogram Transformation: 128 Mel Bins -> (128 x 79)      │
└────────────────────────────────────────────────────────────────────────┘
        │
        ▼  Phase 2: JEPA Backbone Encoding
┌────────────────────────────────────────────────────────────────────────┐
│ 1. 2D Patch Embedding: Patch Size (16, 8) -> Token Dimension D=768      │
│ 2. Masking Module: Random (50%) or Block (50%) Patch Masking           │
│ 3. Pre-LN Transformer Context Encoder (12 Layers, 12 Heads)           │
│    ├── Independent LayerNorms per Layer (layer_norms[0..11])          │
│    └── Learnable Softmax Multi-Layer Fusion: Sum(Softmax(alpha_k) * H_k)│
└────────────────────────────────────────────────────────────────────────┘
        │
        ▼  Phase 3: Representation Pooling & Window Aggregation
┌────────────────────────────────────────────────────────────────────────┐
│ 1. Token Pooling within Window: Statistical (Mean + Max + Std) -> 2304D│
│ 2. Window-to-Recording Aggregation:                                    │
│    ├── Gated Attention MIL Pooling: v = Tanh(W_v h), u = Sigmoid(W_u h) │
│    └── Top-K Peak Window Pooling: mean(TopK(window_embs, K=3))        │
│    └── Output Recording Vector: [ MIL_Emb || TopK_Max_Emb ] (4608D)    │
└────────────────────────────────────────────────────────────────────────┘
        │
        ▼  Phase 4: Classification Probe & Calibrated Thresholding
┌────────────────────────────────────────────────────────────────────────┐
│ 1. Calibrated Soft-Voting Ensemble Probe:                              │
│    ├── Regularized Logistic Regression (C = 0.001)                     │
│    └── RBF Kernel Support Vector Machine (SVC, C = 1.0, Calibrated)   │
│ 2. Decision Threshold Search & Operational Regimes:                    │
│    ├── Mode 1: Balanced Clinical (Threshold = 0.50)  -> 88.07% Acc     │
│    ├── Mode 2: Youden Diagnostic  (Threshold = 0.42)  -> 80.81% Sens    │
│    └── Mode 3: High-Prec Triage   (Threshold = 0.60)  -> 93.80% Spec    │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Phase 1: Signal Preprocessing & Windowing Engine

### 1.1 Resampling & Acoustic Filtering ([`preprocessing/filters.py`](file:///m:/SIDx/2/Repos/HeartSound-JEPA/preprocessing/filters.py))
- **Resampling**: Input PCG signals are resampled from heterogeneous rates ($2000\text{ Hz} \rightarrow 1000\text{ Hz}$).
- **Butterworth Bandpass SOS Filter**: Applies a 4th-order Butterworth filter in Second-Order Sections (SOS) with passband $25\text{ Hz} - 400\text{ Hz}$.
  - $25\text{ Hz}$ cutoff suppresses low-frequency breathing artifacts and baseline wander.
  - $400\text{ Hz}$ cutoff removes high-frequency muscle noise and ambient acoustic interference while retaining critical heart sound harmonics ($S_1, S_2, S_3, S_4$) and cardiac murmurs.

### 1.2 Robust MAD Normalization ([`preprocessing/normalization.py`](file:///m:/SIDx/2/Repos/HeartSound-JEPA/preprocessing/normalization.py))
Standard Z-score normalization is vulnerable to transient high-amplitude friction spikes. HeartSound-JEPA employs Median Absolute Deviation (MAD) normalization:
$$\text{MAD} = \text{median}(|x - \text{median}(x)|)$$
$$x_{\text{norm}} = \frac{x - \text{median}(x)}{\text{MAD} + \epsilon}$$

### 1.3 Window Segmentation & Spectrogram Extraction ([`datasets/heart_sound_dataset.py`](file:///m:/SIDx/2/Repos/HeartSound-JEPA/datasets/heart_sound_dataset.py))
- **Segmentation**: Signals are segmented into $5.0\text{s}$ windows ($5000$ samples) with a $2.5\text{s}$ stride ($50\%$ overlap).
- **Log-Mel Spectrogram**: Converts each window into a 2D time-frequency representation with $128$ Mel frequency bins and $79$ time steps, yielding shape $(1, 128, 79)$.

---

## 3. Phase 2: JEPA Backbone & Multi-Layer Feature Fusion

### 2.1 Patch Embedding & Tokenization ([`models/patch_embedding.py`](file:///m:/SIDx/2/Repos/HeartSound-JEPA/models/patch_embedding.py))
- Non-overlapping 2D convolution with patch size $P_f = 16, P_t = 8$ projects Log-Mel spectrograms into token sequence of dimension $D = 768$:
  $$N_{\text{patches}} = \left(\frac{128}{16}\right) \times \left(\frac{79}{8}\right) = 8 \times 10 = 80 \text{ patches}$$

### 2.2 Un-shared LayerNorms & Multi-Layer Fusion ([`models/encoder.py`](file:///m:/SIDx/2/Repos/HeartSound-JEPA/models/encoder.py))
Standard ViTs share a single `LayerNorm` across all layers, distorting intermediate feature distributions. `AudioJEPAEncoder` implements:
1. **Independent LayerNorms**: `self.layer_norms[i]` normalizes Layer $i$ hidden states ($h_i$) independently.
2. **Softmax-Weighted Layer Fusion**:
   $$\mathbf{w} = \text{softmax}(\boldsymbol{\alpha}), \quad \text{where } \boldsymbol{\alpha} \in \mathbb{R}^{K}$$
   $$\mathbf{H}_{\text{fused}} = \sum_{k=1}^{K} w_k \cdot \text{LayerNorm}_k(\mathbf{h}_{L - K + k})$$
   This dynamic weighted combination preserves multi-scale representations (acoustic transients vs contextual rhythms) without inflating feature dimension.

---

## 4. Phase 3: Representation Pooling & Window Aggregation

### 3.1 Statistical Token Pooling ([`models/pooling.py`](file:///m:/SIDx/2/Repos/HeartSound-JEPA/models/pooling.py))
Within each window, patch tokens $\mathbf{X} \in \mathbb{R}^{N \times D}$ are aggregated via `StatisticalPooling`:
$$\mathbf{h}_{\text{win}} = [\text{Mean}(\mathbf{X}) \parallel \text{Max}(\mathbf{X}) \parallel \text{Std}(\mathbf{X})] \in \mathbb{R}^{3D}$$

### 3.2 Gated Attention MIL & Top-$K$ Peak Window Aggregation ([`evaluation/extract_embeddings.py`](file:///m:/SIDx/2/Repos/HeartSound-JEPA/evaluation/extract_embeddings.py))
To aggregate window vectors $\{\mathbf{h}_w\}_{w=1}^W$ into a recording vector without diluting localized pathological events:
1. **Gated Attention MIL**:
   $$a_w = \frac{\exp\left(\mathbf{w}_a^T (\tanh(\mathbf{V} \mathbf{h}_w) \odot \sigma(\mathbf{U} \mathbf{h}_w))\right)}{\sum_{j=1}^W \exp\left(\mathbf{w}_a^T (\tanh(\mathbf{V} \mathbf{h}_j) \odot \sigma(\mathbf{U} \mathbf{h}_j))\right)}$$
   $$\mathbf{h}_{\text{MIL}} = \sum_{w=1}^W a_w \mathbf{h}_w$$
2. **Top-$K$ Peak Feature Pooling**:
   $$\mathbf{h}_{\text{TopK}} = \text{Mean}(\text{TopK}(\{\mathbf{h}_w\}_{w=1}^W, k=\min(3, W)))$$
3. **Combined Recording Representation**:
   $$\mathbf{h}_{\text{rec}} = [\mathbf{h}_{\text{MIL}} \parallel \mathbf{h}_{\text{TopK}}] \in \mathbb{R}^{4608}$$

---

## 5. Phase 4: Calibrated Classification & Multi-Objective Thresholding

### 5.1 Calibrated Soft-Voting Ensemble Probe ([`evaluation/linear_probe.py`](file:///m:/SIDx/2/Repos/HeartSound-JEPA/evaluation/linear_probe.py))
The downstream probe evaluates recording vectors using a soft-voting ensemble:
- **Logistic Regression**: Regularized $L_2$ probe ($C=0.001$, class-balanced).
- **RBF-Kernel Support Vector Machine (`SVC`)**: Calibrated probability kernel probe ($C=1.0$, $\gamma=\text{scale}$).
- **Ensemble Output**:
  $$P(\text{Abnormal}) = 0.40 \cdot P_{\text{LR}}(\text{Abnormal}) + 0.60 \cdot P_{\text{SVM}}(\text{Abnormal})$$

### 5.2 Multi-Objective Decision Regimes
The decision boundary $\theta$ is calibrated on the validation split:
1. **Mode 1: Balanced Clinical ($\theta = 0.50$)**: Standard diagnostic operating point optimizing Accuracy (88.07%) and F1-Macro (0.8262).
2. **Mode 2: Youden Diagnostic ($\theta = 0.42$)**: Optimizes Youden's Index ($J = \text{Sensitivity} + \text{Specificity} - 1$), achieving **80.81% Sensitivity** and reducing False Negatives to **19**.
3. **Mode 3: High-Precision Triage ($\theta = 0.60$)**: Optimizes Specificity (**93.80%**) and Precision (**73.63%**), reducing False Positives to **24** for high-confidence specialist referral.
