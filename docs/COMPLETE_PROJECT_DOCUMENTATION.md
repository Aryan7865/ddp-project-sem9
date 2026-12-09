# Complete Project Documentation
## Custom CNN-Based 11-Class CT Image Classification

**Guide:** Prof. Jayaganthan R, IIT Madras  
**Dataset:** 64×64 grayscale, 11-class medical images (13,932 train / 2,452 val / 8,827 test)  
**Objective:** Design and rigorously evaluate custom CNN architectures from scratch — no pretrained backbones

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset Analysis](#2-dataset-analysis)
3. [Initial Model Development](#3-initial-model-development)
4. [Experimental Methodology](#4-experimental-methodology)
5. [Six Baseline Experiments](#5-six-baseline-experiments)
6. [Test Set Evaluation](#6-test-set-evaluation)
7. [Optimization Phase — Learning Rate Experiments](#7-optimization-phase--learning-rate-experiments)
8. [Noise Floor Measurement](#8-noise-floor-measurement)
9. [Architecture Experiment — Model D](#9-architecture-experiment--model-d)
10. [Key Findings](#10-key-findings)
11. [Challenges & Where We Got Stuck](#11-challenges--where-we-got-stuck)
12. [Future Directions](#12-future-directions)
13. [Conclusion](#13-conclusion)

---

## 1. Project Overview

This project systematically explored custom CNN architectures for an 11-class medical image classification task. The work was conducted in two sequential phases:

- **Initial Development (6 experiments):** Baseline architecture design, class weighting, augmentation, deeper/regularized variants, and focal loss
- **Optimization Phase (4 additional experiments):** Learning-rate tuning, multi-seed noise-floor measurement, and hypothesis-driven architecture improvement

**Total:** 10 controlled experiments, 3 distinct architectures, rigorous multi-seed evaluation, and one final test-set assessment.

---

## 2. Dataset Analysis

### 2.1 Dataset Properties

| Property | Value |
|---|---|
| Training images | 13,932 |
| Validation images | 2,452 |
| Test images | 8,827 |
| Classes | 11 |
| Resolution | 64×64 px |
| Format | Grayscale (single channel) |
| Data type | uint8, range [0, 255] |
| Labels | Integer-encoded (0–10) |

### 2.2 Class Imbalance

The dataset exhibits significant class imbalance:

- **Largest class (class 6):** 3,464 samples (24.9%)
- **Smallest class (class 2):** 614 samples (4.4%)
- **Imbalance ratio:** 5.64×

This motivated using **Macro F1** as the primary metric rather than accuracy, to ensure all classes are weighted equally regardless of frequency.

### 2.3 Data Quality Checks

- **Duplicate detection:** Zero duplicate images found within or across splits (verified via MD5 hashing)
- **Pixel statistics:** Classes 1 and 2 have near-identical mean pixel intensities (185.14 vs 183.05)
- **Null/blank images:** None found

### 2.4 Preprocessing

Applied identically to train, validation, and test sets:

1. **Normalization:** Pixel values divided by 255 → range [0, 1]
2. **Channel dimension:** Reshaped from (64, 64) to (64, 64, 1) for Conv2D compatibility
3. **Labels:** Kept as integers for use with `sparse_categorical_crossentropy`

---

## 3. Initial Model Development

### 3.1 Baseline Architecture — Model A

**Design philosophy:** Start simple, establish a reliable baseline before adding complexity.

**Architecture:**

```
Input: 64×64×1

Block 1: Conv2D(16, 3×3) → ReLU → MaxPool(2×2)
Block 2: Conv2D(32, 3×3) → ReLU → MaxPool(2×2)
Block 3: Conv2D(64, 3×3) → ReLU → MaxPool(2×2)

Flatten
Dense(64) → ReLU
Dropout(0.5)
Dense(11) → Softmax
```

**Parameters:** 286,219 (majority in Flatten → Dense transition)

**Training setup:**

- Optimizer: Adam (lr = 1e-3)
- Loss: Sparse categorical cross-entropy
- Batch size: 64
- Early stopping: monitor `val_loss`, patience=5, restore best weights
- Model checkpoint: save best validation loss model
- Seed: 42 (with `tf.keras.utils.set_random_seed` and `tf.config.experimental.enable_op_determinism()`)

### 3.2 Baseline Results

| Metric | Validation |
|---|---|
| Accuracy | 89.07% |
| Macro Precision | 88.66% |
| Macro Recall | 83.53% |
| **Macro F1** | **80.53%** |

**Per-class analysis revealed the bottleneck:**

- Class 2 F1: **0.021** (precision 1.000, recall 0.011)
- The model almost never predicts class 2 at all
- **94 out of 95 true class-2 validation samples were predicted as class 1**

This is the single largest confusion pair in the entire 11×11 matrix, nearly double any other pair.

---

## 4. Experimental Methodology

### 4.1 Controlled Experiment Design

Every experiment followed a strict protocol:

1. **Hypothesis:** State the expected improvement mechanism before training
2. **Single change:** Modify exactly one variable relative to baseline
3. **Held constant:** Same data split, same evaluation protocol, same seed (42)
4. **Success/failure criteria:** Defined in advance (primary: Macro F1 > 0.805)
5. **Logging:** Record all metrics, training curves, confusion matrices
6. **Conclusion:** Interpret result honestly — negative results are valid scientific findings

### 4.2 Test Set Discipline

- Test set used **exactly once** after final model selection
- No tuning, retraining, or architectural changes after seeing test results
- Test evaluation serves as an honest final benchmark, not a development metric

---

## 5. Six Baseline Experiments

### Experiment 1: Baseline (Model A)

**Described in Section 3 above.**

**Result:** Validation Macro F1 = **0.8053** → Selected as baseline.

---

### Experiment 2: Class-Weighted Loss

**Hypothesis:** The class imbalance (5.64×) may cause the model to ignore minority classes. Balanced class weights should correct this.

**Change:** `class_weight='balanced'` in `model.fit()`

**Result:**

- Validation Macro F1: **0.7833** (negative, -0.022 vs baseline)
- Class 2 F1: 0.000 (worse than baseline)

**Why it failed:** Classes 1 and 2 have almost equal sample counts (614 vs 634) — the confusion is not due to frequency imbalance but visual similarity. Class weighting does not address pixel-level similarity.

---

### Experiment 3: Data Augmentation

**Hypothesis:** Spatial augmentation should improve generalization and help the model learn invariant features.

**Change:** ImageDataGenerator with:
- Rotation: ±10°
- Width/height shift: ±5%
- Zoom: ±10%
- No horizontal flip (semantic uncertainty for medical images)

**Result:**

- Validation Macro F1: **0.7763** (negative, worst of all experiments)
- Class 2 F1: 0.281 (best for class 2, but overall F1 dropped)

**Why it failed:** Augmentation likely disrupted positional cues the model relied on. Medical images may have anatomically fixed orientations that random rotation disturbs.

---

### Experiment 4: Model B (Deeper Architecture)

**Hypothesis:** More capacity should allow the model to learn finer-grained features.

**Architecture:**

```
4 blocks × 2 conv layers each
Conv2D filters: 32 → 64 → 128 → 256
BatchNormalization after each conv
Global Average Pooling (instead of Flatten)
Dense(128) → Softmax(11)
```

**Parameters:** 602,347

**Result:**

- Validation Macro F1: **0.7918** (negative)
- Training accuracy: 98%+, validation accuracy: 88.6% → overfitting
- Class 2 F1: 0.021 (same as baseline)

**Why it failed:** Capacity without matched regularization led to overfitting. The model memorized training data but did not generalize better.

---

### Experiment 5: Model C (Regularized Architecture)

**Hypothesis:** Moderate capacity with strong regularization should improve stability and generalization.

**Architecture:**

```
4 blocks × 1 conv layer each
Conv2D filters: 32 → 64 → 128 → 128
BatchNormalization
L2 regularization (1e-4)
Global Average Pooling
Dense(64) → Softmax(11)
```

**Parameters:** 250,635

**Training changes:** Patience increased to 8 epochs

**Result:**

- Validation Macro F1: **0.7796** (negative)
- More stable training curves than Model B
- Class 2 F1: 0.079 (slight improvement, but overall F1 lower)

**Why it failed:** Regularization improved training stability but did not address the fundamental confusion between classes 1 and 2.

---

### Experiment 6: Focal Loss

**Hypothesis:** Focal loss focuses on hard examples and should help with the confusable class pair.

**Change:** Implemented focal loss with γ=2.0 (no class-specific α)

**Result:**

- Validation Macro F1: **0.7925** (negative)
- Class 2 F1: 0.021 (no improvement)

**Why it failed:** Focal loss reweights hard examples by prediction confidence, but classes 1 and 2 are hard for a different reason — they are visually similar at the pixel level, not just difficult due to class imbalance or outliers.

---

### 5.7 Summary of Initial Experiments

| Experiment | Architecture / Change | Params | Val Macro F1 | Class 2 F1 | Verdict |
|---|---|---|---|---|---|
| 1. Baseline (Model A) | 3 conv blocks, Flatten, Dense64, Dropout | 286,219 | **0.8053** | 0.0208 | **Selected** |
| 2. Class Weighting | Balanced class weights | 286,219 | 0.7833 | 0.0000 | Negative |
| 3. Augmentation | Rotation/shift/zoom | 286,219 | 0.7763 | 0.2812 | Negative |
| 4. Model B (deeper) | 4 blocks ×2 conv, BN, GAP | 602,347 | 0.7918 | 0.0206 | Negative (overfit) |
| 5. Model C (regularized) | 4 blocks ×1 conv, BN, L2, GAP | 250,635 | 0.7796 | 0.0792 | Negative |
| 6. Focal Loss | Focal loss (γ=2.0) | 286,219 | 0.7925 | 0.0208 | Negative |

**Key finding:** Every alternative reduced Macro F1. The simplest architecture (Model A) was the strongest on validation.

---

## 6. Test Set Evaluation

After selecting Model A as the final model based on validation performance, the test set was evaluated **exactly once**.

### 6.1 Test Results

| Metric | Validation | Test | Gap |
|---|---|---|---|
| Accuracy | 89.07% | 73.39% | -15.68% |
| Macro Precision | 88.66% | 70.07% | -18.59% |
| Macro Recall | 83.53% | 68.57% | -14.96% |
| **Macro F1** | **80.53%** | **68.40%** | **-12.13%** |

### 6.2 Interpretation

The validation-to-test drop is larger than typical run-to-run noise (~1-2%). Two honest hypotheses:

1. **Selection bias:** Comparing six models on one validation set may introduce optimistic bias
2. **Distributional shift:** The validation and test sets may have structural differences we cannot verify without dataset provenance metadata

**Important:** We did not tune or retrain after seeing this result. This is an honest final benchmark, not a development metric.

---

## 7. Optimization Phase — Learning Rate Experiments

After completing the initial six experiments, we investigated whether learning-rate tuning could improve on the baseline.

### Experiment 7: ReduceLROnPlateau

**Hypothesis:** The baseline's noisy validation loss plateau suggests the learning rate is too high for late-stage convergence. Adaptive reduction should stabilize and improve Macro F1.

**Change:** ReduceLROnPlateau callback (monitor `val_loss`, factor=0.5, patience=2, min_lr=1e-5)

**Result:**

- Validation Macro F1: **0.8156**
- 2 learning-rate reductions occurred during training
- **Apparent improvement of +0.0103 over baseline**

**Preliminary conclusion:** Promising result, but requires confirmation across multiple seeds to rule out noise.

---

### Experiment 8: Constant lr=5e-4

**Hypothesis:** A smaller constant learning rate should converge more smoothly to a better minimum.

**Change:** lr = 5e-4 (half the baseline)

**Result:**

- Validation Macro F1: **0.8008**
- Negative — below baseline mean

**Conclusion:** Halving the learning rate did not improve convergence.

---

## 8. Noise Floor Measurement

Before concluding that Exp 7's 0.8156 was a real improvement, we ran a **multi-seed diagnostic** to establish the baseline's natural run-to-run variation.

### 8.1 Method

Retrained the baseline Model A (unchanged architecture and hyperparameters) with 4 different random seeds:

- Seed 42 (original baseline)
- Seed 7
- Seed 123
- Seed 2024

All other variables held constant.

### 8.2 Results

| Seed | Val Accuracy | Val Macro F1 | Class 1 F1 | Class 2 F1 |
|---|---|---|---|---|
| 42 | 89.07% | 0.8053 | 0.6844 | 0.0208 |
| 7 | 88.50% | 0.7973 | 0.0187 | 0.6431 |
| 123 | 87.89% | 0.7973 | 0.6689 | 0.0202 |
| 2024 | 88.74% | 0.8169 | 0.6897 | 0.1698 |
| **Mean** | **88.55%** | **0.8042** | **0.5154** | **0.2135** |
| **Std** | **0.50%** | **0.0093** | **0.3313** | **0.2949** |
| **Min** | **87.89%** | **0.7973** | **0.0187** | **0.0202** |
| **Max** | **89.07%** | **0.8169** | **0.6897** | **0.6431** |

### 8.3 Critical Discovery — Seed-Driven Bistability

**The model exhibits seed-dependent class confusion:**

- Depending on the random seed, the model reliably gets **either class 1 or class 2 right, never both**
- Seed 42: Class 1 F1 = 0.684, Class 2 F1 = 0.021
- Seed 7: Class 1 F1 = 0.019, Class 2 F1 = 0.643
- The model doesn't learn to distinguish them — it commits to one or the other based on initialization

**Noise band for Macro F1:** 0.7973 – 0.8169 (range: 0.020)

**Implication:** Exp 7's 0.8156 falls **inside this noise band**. It was not a real improvement — just a lucky seed outcome.

---

## 9. Architecture Experiment — Model D

### 9.1 Hypothesis

Classes 1 and 2 (femur-left / femur-right) have near-identical pixel statistics. The discriminating detail may be fine-grained and concentrated near object boundaries. The baseline's three successive 2×2 max-pools (64→32→16→8) may discard exactly this detail before the network can use it.

**Proposed solution:** Add one extra 3×3 convolution **before the first max-pool** to extract more fine detail at full 64×64 resolution.

### 9.2 Model D Architecture

```
Input: 64×64×1

Extra conv: Conv2D(16, 3×3) → ReLU
Block 1: Conv2D(16, 3×3) → ReLU → MaxPool(2×2)
Block 2: Conv2D(32, 3×3) → ReLU → MaxPool(2×2)
Block 3: Conv2D(64, 3×3) → ReLU → MaxPool(2×2)

Flatten
Dense(64) → ReLU
Dropout(0.5)
Dense(11) → Softmax
```

**Parameters:** 288,539 (modest increase from 286,219)

### 9.3 Experiment Design

Trained under **3 seeds** (42, 7, 123) from the outset to measure mean performance and avoid single-run false positives.

Two variants tested:

1. **Model D (no L2):** Extra conv layer, no regularization
2. **Model D + L2(1e-4):** Extra conv layer with L2 regularization on the new layer only (informed by Model C's finding that L2 improved training stability)

### 9.4 Results

| Variant | Seed | Val Macro F1 | Class 1 F1 | Class 2 F1 |
|---|---|---|---|---|
| Model D (no L2) | 42 | 0.8014 | 0.6735 | 0.1132 |
| Model D (no L2) | 7 | 0.8222 | 0.1345 | 0.6357 |
| Model D (no L2) | 123 | 0.8188 | 0.0893 | 0.6434 |
| **Mean (no L2)** | — | **0.8141** | **0.2991** | **0.4641** |
| **Std (no L2)** | — | **0.0111** | **0.3073** | **0.2954** |
| | | | | |
| Model D + L2 | 42 | 0.8083 | 0.6526 | 0.1250 |
| Model D + L2 | 7 | 0.8171 | 0.1587 | 0.6171 |
| Model D + L2 | 123 | 0.8130 | 0.0360 | 0.6286 |
| **Mean (+ L2)** | — | **0.8128** | **0.2824** | **0.4569** |
| **Std (+ L2)** | — | **0.0044** | **0.3174** | **0.2741** |

### 9.5 Analysis

**Macro F1:**

- Model D (no L2): 0.814 ± 0.011
- Model D + L2: 0.813 ± 0.004
- Baseline noise ceiling: 0.817

**Verdict:** Does not clear the noise ceiling. Neither variant shows a statistically confident improvement over baseline.

**Bistability persists:**

- Model D exhibits the same seed-driven class 1/2 flip as baseline
- It doesn't resolve the confusion — it just shifts which class it gets right depending on the seed

**Conclusion:** Adding a pre-pool convolution did not address the fundamental confusion between these visually similar classes.

---

## 10. Key Findings

### 10.1 Across All 10 Experiments

1. **The simplest model won:** Model A (286K params) had the highest validation Macro F1 and was selected on evidence, not by default
2. **Increased complexity did not help:** Model B (602K params) overfit; Model C (251K params) with L2 was more stable but still below baseline
3. **Class 1/2 confusion is the bottleneck:** 94 of 95 true class-2 samples predicted as class 1 in baseline
4. **Seed-driven bistability:** The model flips which of class 1/2 it confuses based on random initialization alone
5. **Noise floor established:** Baseline Macro F1 varies 0.797–0.817 across seeds (std ≈ 0.009)
6. **No experiment beat baseline with confidence:** All 10 experiments either reduced Macro F1 or fell within the noise band

### 10.2 Test Set Gap

- Validation Macro F1: 0.805
- Test Macro F1: 0.684
- Gap: -0.121 (larger than noise)

Two hypotheses (neither proven):

1. Comparing 6 models on one validation set may introduce optimistic bias
2. Possible distributional difference between validation and test splits

---

## 11. Challenges & Where We Got Stuck

### 11.1 The Confusable Class Pair

**Classes 1 and 2 are nearly indistinguishable at the pixel level:**

- Mean pixel intensities: 185.14 vs 183.05 (0.5% difference)
- The model's confidence on these errors (~57%) is much lower than on correct predictions (~94%) — indicating genuine uncertainty, not overconfidence
- This is not a labeling error or data quality issue — it's an inherent difficulty in the visual similarity of the classes

### 11.2 Why Standard Techniques Didn't Work

- **Class weighting:** Corrects for frequency imbalance, not visual similarity
- **Augmentation:** Likely disrupted anatomical orientation cues
- **More capacity (Model B):** Led to overfitting without improving the class 1/2 problem
- **Regularization (Model C):** Stabilized training but didn't resolve the confusion
- **Focal loss:** Reweights hard examples by confidence, but this confusion is structural, not confidence-based
- **Learning-rate tuning:** Appeared to help (Exp 7: 0.816) but was revealed as noise by the multi-seed diagnostic
- **Extra pre-pool conv (Model D):** Preserved more detail but did not escape the bistability

### 11.3 The Bistability Problem

**The most important finding of the project:**

The model doesn't learn to distinguish classes 1 and 2 — it learns to commit to one or the other based on which random initialization it receives. This is not a solvable problem through single-model architectural tweaks or hyperparameter tuning alone.

---

## 12. Future Directions

### 12.1 Ensemble the Seed Models

**Why:** Different seeds get different classes right. Averaging their predictions could recover both.

**How:**

1. Load the 4 baseline seed models (seeds 42, 7, 123, 2024)
2. Generate predictions on validation and test sets for each model
3. Average the softmax outputs (or use majority voting)
4. Evaluate the ensemble Macro F1

**Expected outcome:**

- Macro F1 > 0.82 on validation (breaking the noise ceiling)
- Improved class 1 and class 2 F1 simultaneously
- Test set performance improvement

**Implementation:** ~20 lines of code, no retraining required

---

### 12.2 Grad-CAM Visualization

**Why:** Understand what the model looks at for classes 1 and 2. This can reveal whether there are discriminative regions or confirm that the visual similarity is insurmountable.

**How:**

1. Use `tf-keras-vis` library
2. Generate Grad-CAM heatmaps for class 1 and class 2 predictions
3. Overlay on original images
4. Compare heatmaps for correct vs incorrect predictions

**Expected outcome:**

- If heatmaps focus on different regions: opportunity for attention-based architectures
- If heatmaps are nearly identical: confirms visual similarity is the root cause

---

### 12.3 Two-Stage Classification

**Why:** Separate the 11-class problem from the confusable pair.

**How:**

- **Stage 1:** 11-class CNN (use existing Model A)
- **Stage 2:** Binary classifier (1 vs 2 only) trained specifically on the confusable pair
- Route predictions: if Stage 1 predicts class 1 or 2, defer to Stage 2 for final decision

**Expected outcome:**

- Stage 2 can focus all its capacity on the single distinction
- Improved class 1 and class 2 F1 without sacrificing other classes

**Challenge:** Requires careful validation split handling to avoid leakage

---

### 12.4 Transfer Learning with Medical ImageNet

**Why:** Pretrained medical-domain features (e.g., models trained on ChestX-ray14, CheXpert, or RadImageNet) may capture anatomical patterns our custom CNN misses.

**How:**

1. Use a small pretrained model (ResNet18 or EfficientNet-B0) fine-tuned on medical images
2. Replace the classification head with a new 11-class softmax
3. Fine-tune on this dataset
4. Compare Macro F1 against custom CNN baseline

**Expected outcome:**

- Establish a benchmark: does transfer learning beat custom CNN?
- If yes: adoption; if no: custom CNNs remain the better approach for this data

**Note:** This requires revisiting the "custom CNN only" constraint with the professor.

---

### 12.5 Mixup or CutMix Augmentation

**Why:** More sophisticated augmentation than rotation/zoom, specifically designed to help with confusable classes by blending training examples.

**How:**

1. Implement Mixup (linear interpolation of image pairs and labels)
2. Train baseline Model A with Mixup augmentation
3. Evaluate Macro F1 and class 1/2 F1

**Expected outcome:**

- Smoother decision boundaries
- Improved generalization on visually similar classes

---

### 12.6 Hyperparameter Search

**Why:** Systematic exploration of hyperparameters may find better configurations than the hand-picked ones.

**How:**

1. Use Keras Tuner or Optuna
2. Search space: learning rate, dropout rate, dense layer size, conv filter counts, batch size
3. Optimize for validation Macro F1
4. Confirm best config across multiple seeds

**Expected outcome:**

- Small but consistent improvement (±1-2% Macro F1)
- More confidence in the selected hyperparameters

---

### 12.7 Class 1 vs Class 2 Deep Dive

**Why:** Investigate whether these are truly mislabeled or if there's a semantic overlap we're missing.

**How:**

1. Manual inspection of all class 1 and class 2 training images
2. Consult medical imaging literature (if dataset provenance is confirmed as OrganSMNIST, look up femur-left vs femur-right labeling criteria)
3. Check for systematic patterns in misclassifications (e.g., specific orientations or brightness levels)

**Expected outcome:**

- Either: discover labeling errors → request corrected labels
- Or: confirm the visual similarity is legitimate → justify ensemble/two-stage approaches

---

## 13. Conclusion

This project delivered a complete, rigorously evaluated custom CNN pipeline for 11-class medical image classification. Across 10 controlled experiments, the simplest architecture (Model A, 286K parameters) emerged as the strongest on validation, with Macro F1 = 0.805.

**What worked:**

- Controlled experimental methodology
- Multi-seed noise-floor measurement to avoid false positives
- Honest reporting of negative results
- Identifying the seed-driven bistability as the key challenge

**What didn't work:**

- Class weighting, augmentation, deeper architectures, regularization, focal loss, learning-rate tuning, and a hypothesis-driven architecture change all failed to improve Macro F1 with statistical confidence

**The central finding:**

The model exhibits **seed-driven bistability** on classes 1 and 2 (femur-left / femur-right) — it reliably gets one right and the other wrong, with the choice determined by random initialization. This is not a solvable problem through single-model architectural tweaks alone.

**Test set benchmark:**

- Accuracy: 73.4%
- Macro F1: 0.684

This gap from validation (0.805 → 0.684) is larger than noise and remains unexplained, though selection bias and distributional shift are plausible hypotheses.

**Future work:**

Ensembling the seed models is the highest-impact next step, followed by Grad-CAM visualization and two-stage classification to directly address the confusable pair.

---

## Appendix: File Structure

```
organ_cnn_project.ipynb        Complete pipeline: EDA, training, evaluation (138 cells)
results/metrics/               Experiment logs (CSV, JSON)
results/figures/               24 figures (confusion matrices, training curves, error analysis)
phase1_final/                  Technical report, PPT deck, speaker notes
phase2/notebooks/              Continuation experiments (learning rate, seed diagnostic, Model D)
phase2/results/                Experiment logs for Exp 7–10
phase2/figures/                8 figures (seed diagnostic, continuation results)
README.md                      Project overview and results summary
phase2/README.md               Optimization phase summary
COMPLETE_PROJECT_DOCUMENTATION.md  This file
```

---

**End of Documentation**
