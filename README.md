# GROUP21_CENG313 — BirdCLEF 2025: Bird Species Identification

| | |
| :--- | :--- |
| **Member** | Mahmut Eren Sarıcaoğlu |
| **Student ID** | 23118080029 |
| **GitHub** | mahmuterensrc |
| **Group ID** | 21 |
| **Kaggle Competition** | [BirdCLEF 2025](https://www.kaggle.com/c/birdclef-2025) |

## 1. The Competition

The dataset consists of continuous, unconstrained environmental audio recordings from diverse geographical locations. The task is to identify which species vocalize in every 5-second audio segment.

* **Input:** `.ogg` focal audio clips organized by species under `train_audio/`, unlabeled 60-second environmental recordings in `train_soundscapes/`, and hidden 60-second test recordings in `test_soundscapes/`.
* **Labels:** `train.csv` → `primary_label` (target species) and `secondary_labels` (background species).
* **Official Metric:** Macro-Averaged ROC-AUC (one-vs-rest across all 206 species). On our local validation split, we also track **Macro-F1** and **Accuracy** to monitor minority-class performance under severe class imbalance.
* **Submission:** A CSV file (`submission.csv`) predicting species probabilities for every 5-second window (`row_id`) of the hidden test soundscapes.

## 2. Approach

### Assignment 1 — EDA & Baseline (`assignment1_eda_baseline.ipynb`)

* **EDA:** Structural and acoustic analyses highlighted four main challenges:
  * **Class Imbalance:** 28,564 samples across 206 species following a steep long-tailed distribution.
  * **Duration Variance:** Audio clips range from 0.87 to 443 seconds. File counts alone are misleading—some minority classes contain as little as 11 seconds of total audio.
  * **Metadata Bias:** Many recordings have `0.0` quality ratings or `"Unknown"` recordists. These were retained to keep the model exposed to noisy, real-world audio.
  * **Label Noise:** Frequent `secondary_labels` mean a single random 5-second crop often captures silence or a background species instead of the primary target.
* **Preprocessing:** Geolocation columns (`latitude`, `longitude`) were dropped. Variable-length 1D waveforms (32 kHz) were dynamically cropped or zero-padded to 5 seconds and converted to 128-band log-Mel spectrograms on the GPU.
* **Baseline (80/20 Stratified Split):** Pre-trained **ResNet-18** adapted for single-channel Mel-spectrogram input, trained with Adam and standard Cross-Entropy Loss (`0.6335` Val Accuracy).

### Assignment 2 — Iterative Modeling, Domain Adaptation & Error Analysis (`assignment2_solution.ipynb`)

Modeling was structured in two phases, with each decision directly addressing a measured bottleneck:

#### Phase 1 — Focal Audio Pipeline & Error Analysis
1. **Backbone & Imbalance Control (EfficientNet-B0):** Replaced ResNet-18 with single-channel **EfficientNet-B0** (`Dropout=0.3`), Damped Inverse-Frequency Class-Weighted Cross-Entropy ($w_c \propto 1/\sqrt{N_c}$) with Label Smoothing (`0.1`), GPU **SpecAugment**, `AdamW`, and `CosineAnnealingLR` (FP32 for numerical stability).
2. **Solving Single-Crop Bias (5s Chunking + Max Pooling):** Splitting validation recordings into consecutive 5-second chunks (up to 60s) and applying class-wise **Max Pooling** raised EfficientNet-B0 by **+10.99% Accuracy** and **+9.20% Macro-F1** without retraining.
3. **I/O Tuning & Stronger Backbone (ConvNeXt-Tiny + Mixup):** Tuning `DataLoader` workers (`num_workers=8`, `persistent_workers=True`, `prefetch_factor=4`) eliminated CPU `.ogg` decoding stalls (>60% faster epochs). Training **ConvNeXt-Tiny** (`lr=3e-4`, 15 epochs) with **Mixup** (`alpha=0.4`, `p=0.5`) and SpecAugment raised chunked validation to `0.8661` Accuracy / `0.7989` Macro-F1.
4. **Phase 1 Cross-Family Ensemble:** Weighted chunk-level averaging (`0.65 ConvNeXt-Tiny + 0.35 EfficientNet-B0`) reached **`0.8736` Accuracy / `0.8044` Macro-F1 / `0.9887` Macro ROC-AUC** locally and **`0.81480` Private LB (`0.80439` Public LB)** on Kaggle Late Submission.

#### Phase 2 — Closing the Focal-to-Passive Domain Gap
Comparing local validation (`0.9887`) against Kaggle Private LB (`0.81480`) exposed two structural gaps: single-label Softmax vs. multi-species soundscapes, and clean focal audio vs. passive field recordings.

5. **Multi-Label BCE + `secondary_labels`:** Switched from `CrossEntropyLoss` to **`BCEWithLogitsLoss`** with independent **Sigmoid** outputs, incorporating `secondary_labels` (`weight=0.5`) into the target vector. Trained for 15 epochs (`lr=3e-4`), this standalone **ConvNeXt-Tiny (BCE)** reached `0.9876` single-crop Val Macro ROC-AUC and—paired with **Temporal Smoothing** (`0.2 / 0.6 / 0.2`)—lifted Kaggle Private LB to **`0.82802`** (+0.01322 over the 2-model CE ensemble).
6. **Soft Pseudo-Labeling on `train_soundscapes`:** Scored 2,500 unlabeled 60-second soundscapes (30,000 5s chunks) with the BCE teacher and Temporal Smoothing, selecting up to 10,000 high-confidence vocalizations (`max_prob >= 0.20`) plus 2,000 ambient/silence anchors (`max_prob <= 0.05`). Cached selected chunks to SSD (`int16`) and combined them with `train_audio` using cross-domain Mixup (`p=0.6`):
   * Fine-tuned **ConvNeXt-Tiny (PL)** for 8 epochs (`lr=1e-4`), achieving `0.9880` best / `0.9876` final Val Macro ROC-AUC (`Val Loss: 0.0077`).
   * Trained a second architecture family, **EfficientNetV2-S (Noisy Student)**, from ImageNet weights on the combined focal + pseudo-labeled dataset for 15 epochs (`lr=5e-4`), reaching `0.9872` Val Macro ROC-AUC (`Val Loss: 0.0078`).
7. **Final BCE Ensemble & Post-Processing:** Combined **`0.55 * ConvNeXt-Tiny (PL) + 0.45 * EfficientNetV2-S (PL)`** with **Temporal Smoothing** (`alpha=0.20`) and **File-Level Clip Mean Blending** (`0.85 * smoothed + 0.15 * clip_mean`), reaching **`0.84865` Private LB (`0.82742` Public LB)**.

## 3. Results, Ablation Study & Error Analysis

### Phase 1: Held-Out Validation Progression (20% Stratified Split, 5,713 Clips)

| Stage / Experiment | Val Accuracy | Val Macro-F1 | Val Macro ROC-AUC |
| :--- | :---: | :---: | :---: |
| Assignment 1: ResNet-18 Baseline (Single 5s Crop) | 0.6335 | – | – |
| Exp 1: EfficientNet-B0 + Weighted CE + SpecAugment (Single Crop) | 0.7203 | 0.6464 | – |
| Exp 1 + 5s Chunking & Max Pooling | 0.8302 | 0.7384 | – |
| Exp 2: ConvNeXt-Tiny + Mixup + SpecAugment (Single Crop) | 0.7500 | 0.6756 | – |
| Exp 2 + 5s Chunking & Max Pooling | 0.8661 | 0.7989 | – |
| Phase 1 Ensemble: ConvNeXt-Tiny (0.65) + EfficientNet-B0 (0.35) | **0.8736** | **0.8044** | **0.9887** |

![Ablation Study](figures/ablation_study.png)

### Phase 2: Multi-Label BCE, Pseudo-Labeling & Kaggle LB Progression

| Iteration / Model | Local Val ROC-AUC (Single Crop) | Kaggle Public LB | Kaggle Private LB | Private Gain |
| :--- | :---: | :---: | :---: | :---: |
| Phase 1 CE Ensemble (`ConvNeXt-Tiny` + `EffNet-B0`) | 0.9887 *(chunked)* | 0.80439 | 0.81480 | Baseline |
| Standalone `ConvNeXt-Tiny` (BCE + `secondary_labels` + Smoothing) | 0.9876 | 0.81366 | 0.82802 | +0.01322 |
| **BCE PL Ensemble (`0.55 ConvNeXt-Tiny PL` + `0.45 EffNetV2-S PL`) + Clip Blending** | **0.9876 / 0.9872** | **0.82742** | **0.84865** | **+0.03385** |

### Key Error Analysis Findings

* **Acoustically Coherent Confusions (`figures/top_confusions.png`):** Across 5,713 validation clips, the single most frequent misclassification occurred only 6 times. Nearly all top errors occur between taxonomically close sister species with overlapping vocalizations (e.g., Tanagers `bugtan ↔ paltan1`, Potoos `grepot1 → compot1`, Woodcreepers `spbwoo1 / crcwoo1 ↔ linwoo1`, Wrens `bubwre1 → wbwwre1`).
* **Long-Tail Data Scarcity (`figures/f1_vs_sample_count.png`):** Species with >50 training recordings consistently cluster between `0.75` and `0.98` F1. The remaining `0.0` F1 failures come almost exclusively from extreme minority classes (2–9 training clips), mostly non-avian taxa (amphibians/insects with numeric IDs).
* **Domain Shift Verified Experimentally:** Transitioning from focal-only Cross-Entropy (`0.81480` Private LB) to Multi-Label BCE (`0.82802`) and soft Pseudo-Labeling with a cross-family Noisy Student ensemble (`0.84865`) closed **+3.39 points** of the focal-to-passive gap without external datasets.

## 4. Repository Layout

```text
GROUP21_CENG313/
├── README.md
├── requirements.txt
├── .gitignore
├── assignment1_eda_baseline.ipynb   # Assignment 1: EDA and ResNet-18 baseline
├── assignment2_solution.ipynb       # Assignment 2: Phase 1 (CE, Chunking, Error Analysis) & Phase 2 (BCE, PL, Noisy Student)
├── src/
│   ├── __init__.py
│   ├── data.py                      # PyTorch Dataset, audio loading, padding/cropping
│   ├── models.py                    # ResNet-18, EfficientNet-B0, ConvNeXt-Tiny architectures
│   └── engine.py                    # Training (SpecAugment, Mixup), single-crop, chunked & ensemble eval
├── figures/                         # Learning curves, ablation chart, error analysis plots
├── data/                            # NOT committed (Kaggle rules + file size)
└── submissions/                     # Kaggle Late Submission screenshots (V1, V4, V5) and logs
```

## 5. How to Run

1. Join the [BirdCLEF 2025](https://www.kaggle.com/c/birdclef-2025) competition on Kaggle and accept the rules.
2. Download your `kaggle.json` API token from Kaggle → Settings → API → **Create New Token**.
3. Open `assignment1_eda_baseline.ipynb` or `assignment2_solution.ipynb` in Google Colab (GPU runtime recommended; A100/L4 tested).
4. Upload `kaggle.json` to `/content/` in Colab.
5. Run all cells. The setup cell clones the repository, downloads and extracts the dataset into `/content/data/`, and executes training, evaluation, pseudo-labeling, and plotting.

For local execution: run `pip install -r requirements.txt`, place the competition data under `data/`, and run the notebooks. Model checkpoints (`*.pth`) and `data/` are excluded via `.gitignore`.

## 6. Progress Log

| Date | Work |
| :--- | :--- |
| 01/11/2026 | Repository structure created and GitHub organization transfer completed. |
| 02/11/2026 | PyTorch custom dataset, DataLoader, and on-the-fly GPU Mel-spectrogram pipeline implemented. |
| 05/11/2026 | Comprehensive EDA (class distribution, exact durations, background noise, metadata quality) performed. |
| 10/11/2026 | ResNet-18 baseline model trained (10 epochs) and evaluated on 80/20 stratified split. |
| 13/11/2026 | Assignment 1 review and finalization completed. |
| 27/12/2026 | Implemented EfficientNet-B0 with Damped Weighted CE, Label Smoothing, SpecAugment, and CosineAnnealingLR; diagnosed FP16/FocalLoss NaN instability and switched to FP32. |
| 28/12/2026 | Added 5s Chunking + Max Pooling evaluation (+9.2% Macro-F1); resolved A100 DataLoader I/O bottleneck; trained ConvNeXt-Tiny + Mixup (`0.7989` Macro-F1) and built Phase 1 ensemble (`0.8044` Macro-F1, `0.9887` Macro ROC-AUC). |
| 29/12/2026 | Completed first Kaggle Late Submission (`0.81480` Private LB) and Error Analysis; trained Multi-Label BCE `ConvNeXt-Tiny` with `secondary_labels` (`0.9876` Val AUC, `0.82802` Private LB with Temporal Smoothing). |
| 30/12/2026 | Generated soft pseudo-labels on 2,500 `train_soundscapes`, fine-tuned `ConvNeXt-Tiny (PL)`, trained Noisy Student `EfficientNetV2-S (PL)`, achieved **`0.84865` Private LB** with cross-family BCE ensemble + clip blending, and finalized Assignment 2 documentation. |

## 7. Kaggle Submission History

| Date | Submission | Model & Post-Processing | Evaluation Type | Public Score | Private Score |
| :--- | :--- | :--- | :--- | :---: | :---: |
| 2026-11-12 | Baseline | ResNet-18 (Single Crop) | 20% Held-Out Val (Accuracy) | 0.6335 | N/A |
| 2026-12-29 | V1.1.1 | ConvNeXt-Tiny (0.65) + EffNet-B0 (0.35) — CE Softmax | Kaggle Late Submission (Macro ROC-AUC) | 0.80439 | 0.81480 |
| 2026-12-29 | V4 | ConvNeXt-Tiny — Multi-Label BCE + Temporal Smoothing | Kaggle Late Submission (Macro ROC-AUC) | 0.81366 | 0.82802 |
| 2026-12-30 | **V5** | **ConvNeXt-Tiny PL (0.55) + EffNetV2-S PL (0.45) — BCE + Smoothing + Clip Blending** | **Kaggle Late Submission (Macro ROC-AUC)** | **0.82742** | **0.84865** |

*Note: All Late Submission screenshots are stored under `submissions/`. Top competition solutions reached `~0.93` Private Macro ROC-AUC using multi-round pseudo-labeling and larger multi-backbone ensembles; our two-phase progression lifted Private LB from `0.81480` to `0.84865` without external data.*