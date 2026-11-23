# Research Problem, Market Gaps, and Contributions of HeartSound-JEPA

## 1. Clinical Background & Significance

Cardiovascular diseases (CVDs) remain the leading cause of global mortality, accounting for nearly 18.6 million deaths annually. Phonocardiography (PCG)—the non-invasive digital recording of cardiac acoustic vibrations—serves as a primary clinical screening modality. PCG signals capture the mechanical dynamics of heart valves, turbulent blood flow, and structural cardiac abnormalities manifested as valvular murmurs (e.g., aortic stenosis, mitral regurgitation) and gallop rhythms ($S_3, S_4$).

Despite its cost-effectiveness and accessibility in point-of-care screening, manual PCG interpretation suffers from high intra-observer variability and heavily relies on specialized clinical expertise. Automated machine learning solutions offer transformational potential for early CVD screening, particularly in low-resource and primary care environments.

---

## 2. Critical Research Gaps in Existing PCG Literature

Existing deep learning and self-supervised architectures for audio and PCG analysis exhibit three fundamental structural limitations:

### Gap A: Signal Dilution from Naive Temporal Mean-Pooling
- **Problem**: PCG recordings typically span 10 to 60 seconds (containing 15–80 cardiac cycles). Pathological anomalies—such as transient systolic clicks, soft diastolic murmurs, or localized valve friction sounds—often manifest in only 1 or 2 cardiac cycles out of an entire recording.
- **Limitation**: Conventional approaches apply global unweighted mean-pooling across windows or time frames. This arithmetic averaging dilutes sparse, localized pathological signals into baseline background noise, causing high **False Negative** rates in mild or intermittent cardiac conditions.

### Gap B: Representation Distortion & Layer Collapse in Standard JEPAs
- **Problem**: Self-supervised Joint-Embedding Predictive Architectures (JEPA) capture rich contextual representations without relying on contrastive negative pairs. However, standard Transformer encoders collapse or distort representations when aggregating multi-layer outputs:
  1. **Shared LayerNorm Parameter Distortion**: Applying a single, shared `LayerNorm` instance across different Transformer layers forces distinct lower-level acoustic/spectral features and higher-level temporal/contextual features into a unified affine distribution, distorting intermediate representations.
  2. **Unweighted Feature Dimension Inflation**: Concatenating raw hidden states ($D \times K$, e.g., $768 \times 3 = 2304$) without adaptive weighting leads to high-dimensional feature inflation relative to small medical sample sizes ($N_{train} \approx 1000$), increasing downstream probe variance and **False Positives**.

### Gap C: Rigid Decision Thresholds Ignoring Clinical Triage Realities
- **Problem**: Conventional machine learning models default to a fixed decision threshold ($\theta = 0.50$).
- **Limitation**: Clinical workflows demand flexible operational regimes depending on the deployment setting:
  - *Primary Diagnostic Screening*: Prioritizes High Sensitivity/Recall to avoid missing true cardiac pathologies (minimizing False Negatives).
  - *Secondary Triage / Referral*: Prioritizes High Precision & Specificity to avoid overloading cardiology specialist queues with non-cardiac noise or friction artifacts (minimizing False Positives).

---

## 3. Core Contributions & Novelty of HeartSound-JEPA

**HeartSound-JEPA** addresses these gaps through three integrated architectural innovations:

### Contribution 1: Hierarchical Multi-Layer Feature Fusion with Un-shared LayerNorms
- Establishes independent LayerNorm modules for each Transformer encoder block, preserving distinct feature statistics across network depths.
- Introduces a learnable Softmax-weighted layer aggregation parameter ($\boldsymbol{\alpha}$) that adaptively weights representations from trailing encoder layers, preventing dimension inflation while extracting rich hierarchical features.

### Contribution 2: Hybrid Gated-Attention MIL & Top-$K$ Peak Window Aggregation
- Combines Multiple-Instance Learning (MIL) gated attention with Top-$K$ peak window feature extraction ($k=\min(3, W)$).
- Dynamically assigns high attention weights to pathological cardiac windows while explicitly retaining maximum-energy anomaly representations, solving the long-standing signal dilution problem.

### Contribution 3: Calibrated Ensemble & Multi-Objective Operational Regimes
- Integrates a soft-voting ensemble probe blending regularized Logistic Regression and Platt-calibrated Support Vector Machines (`SVC`).
- Validates three distinct clinical decision thresholds:
  1. **Balanced Clinical Mode ($\theta = 0.50$)**: 88.07% Accuracy, 0.9368 ROC-AUC, 0.8262 F1-Macro.
  2. **Youden Diagnostic Mode ($\theta = 0.42$)**: 80.81% Sensitivity (Abnormal Recall), reducing False Negatives down to **19**.
  3. **High-Precision Triage Mode ($\theta = 0.60$)**: 93.80% Specificity (Normal Recall), reducing False Positives to **24**.

---

## 4. Summary of Paper Claims & Benchmark Results

```
+-----------------------------------------------------------------------------------+
|                            HEARTSOUND-JEPA BENCHMARK                              |
+-----------------------------------+------------------+--------------------+-------+
| Metric                            | Previous Baseline| Optimized JEPA     | Rel.  |
+-----------------------------------+------------------+--------------------+-------+
| ROC-AUC                           |      0.8728      |     0.9368         | +7.3% |
| Accuracy                          |      77.78%      |     88.07%         | +13.2%|
| Balanced Accuracy                 |      77.78%      |     84.61%         | +8.8% |
| Sensitivity (Abnormal Recall)     |      77.78%      |  78.79% (80.81% Y) | +3.9% |
| Specificity (Normal Recall)       |      77.78%      |     90.44%         | +16.3%|
| F1-Score (Macro)                  |      0.5878      |     0.8262         | +40.6%|
| Precision                         |      47.24%      |     67.83%         | +43.6%|
+-----------------------------------+------------------+--------------------+-------+
```
