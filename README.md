# GROUP21\_CENG313 — BirdCLEF 2025: Bird Species Identification

|  |  |
| :---- | :---- |
| **Member** | Mahmut Eren Sarıcaoğlu |
| **Student ID** | 23118080029 |
| **GitHub** | mahmuterensrc |
| **Group ID** | 21 |
| **Kaggle Competition** | [BirdCLEF 2025](https://www.kaggle.com/c/birdclef-2025) |

## 1\. The Competition

The dataset consists of continuous, unconstrained environmental audio recordings from diverse geographical locations. The goal is to build a deep learning model capable of identifying the species vocalizing in each 5-second audio segment.

* **Input:** `.ogg` audio files organized by species under `train_audio/` (e.g., `train_audio/amekes/XC5018.ogg`), and continuous 60-second environmental recordings in `test_soundscapes/`.  
* **Labels:** `train.csv` → `primary_label` (target species) and `secondary_labels` (background species).  
* **Official Metric:** Macro-Averaged ROC-AUC (one-vs-rest across all species). Internally, we also track **Macro-F1** and **Accuracy** on our held-out validation split to directly monitor minority-class performance under severe class imbalance.  
* **Submission:** A CSV file (`submission.csv`) predicting species probabilities for every 5-second window (`row_id`) of the hidden test soundscapes.

## 2\. Approach

### Assignment 1 — EDA & Baseline (`assignment1_eda_baseline.ipynb`)

* **EDA:** Structural and acoustic analyses highlighted four main challenges:  
  * **Class Imbalance:** 28,564 samples across 206 species following a steep long-tailed distribution.  
  * **Duration Variance:** Audio clips range from 0.87 to 443 seconds. File counts alone are misleading—some minority classes contain as little as 11 seconds of total audio.  
  * **Metadata Bias:** Many recordings have `0.0` quality ratings or `"Unknown"` recordists. These were retained to keep the model exposed to noisy, real-world audio.  
  * **Label Noise:** Frequent `secondary_labels` mean a single random 5-second crop often captures silence or a background species instead of the primary target.  
* **Preprocessing:** Geolocation columns (`latitude`, `longitude`) were dropped. Variable-length 1D waveforms (32 kHz) were dynamically cropped or zero-padded to 5 seconds and converted to 128-band log-Mel spectrograms on the GPU.  
* **Baseline (80/20 Stratified Split):** Pre-trained **ResNet-18** adapted for single-channel Mel-spectrogram input, trained with Adam and standard Cross-Entropy Loss (`0.6335` Val Accuracy).

### Assignment 2 — Iterative Modeling, Ensembling & Error Analysis (`assignment2_solution.ipynb`)

Each modeling decision in Assignment 2 directly targeted a failure mode identified in Assignment 1:

1. **Class Imbalance & Overfitting Control (Experiment 1 — EfficientNet-B0):**  
   * Replaced ResNet-18 with a pre-trained **EfficientNet-B0** (single-channel stem \+ Dropout 0.3).  
   * Replaced unweighted Cross-Entropy with **Damped Inverse-Frequency Class-Weighted Cross-Entropy** (${w}_{c}\propto 1/\sqrt{{N}_{c}}$) combined with **Label Smoothing (`0.1`)** to lift minority species without destabilizing gradients.  
   * Added on-the-fly GPU **SpecAugment** (Frequency & Time Masking), `AdamW`, and `CosineAnnealingLR` (15 epochs, FP32 for numerical stability).  
2. **Solving the Single-Crop Bottleneck (Chunking \+ Max Pooling):**  
   * Instead of evaluating long recordings on a single 5-second slice, validation audio files are split into consecutive 5-second chunks (up to 12 chunks / 60s), passed through the model, and aggregated via **class-wise Max Pooling**. This alone boosted EfficientNet-B0 by **\+10.99% Accuracy** and **\+9.20% Macro-F1** without retraining.  
3. **Eliminating CPU I/O Bottlenecks & Stronger Architecture (Experiment 2 — ConvNeXt-Tiny \+ Mixup):**  
   * Profiling showed the A100 GPU idling below 20% utilization due to `.ogg` decoding overhead. Tuning the `DataLoader` (`num_workers=8`, `batch_size=64`, `persistent_workers=True`, `prefetch_factor=4`) cut training time from \~5 minutes/epoch to \~1m 38s/epoch.  
   * Trained **ConvNeXt-Tiny** (`lr=3e-4`, 15 epochs) with **Mixup** (`alpha=0.4`, `p=0.5`) alongside SpecAugment. Mixup closed the train-validation generalization gap observed in Experiment 1 and simulated overlapping background calls (`secondary_labels`).  
4. **Cross-Family Ensembling:**  
   * Combined **ConvNeXt-Tiny (0.65)** and **EfficientNet-B0 (0.35)** using weighted probability averaging per 5-second chunk followed by Max Pooling.

## 3\. Results, Ablation Study & Error Analysis

### Held-Out Validation Progression (20% Stratified Split, 5,713 Clips)

| Stage / Experiment | Val Accuracy | Val Macro-F1 | Val Macro ROC-AUC |
| :---- | :---: | :---: | :---: |
| Assignment 1: ResNet-18 Baseline (Single 5s Crop) | 0.6335 | – | – |
| Exp 1: EfficientNet-B0 \+ Weighted CE \+ SpecAugment (Single Crop) | 0.7203 | 0.6464 | – |
| Exp 1 \+ 5s Chunking & Max Pooling | 0.8302 | 0.7384 | – |
| Exp 2: ConvNeXt-Tiny \+ Mixup \+ SpecAugment (Single Crop) | 0.7500 | 0.6756 | – |
| Exp 2 \+ 5s Chunking & Max Pooling | 0.8661 | 0.7989 | – |
| **Final Ensemble: ConvNeXt-Tiny (0.65) \+ EfficientNet-B0 (0.35)** | **0.8736** | **0.8044** | **0.9887** |

![Ablation Study](figures/ablation_study.png)

### Key Error Analysis Findings

* **Acoustically Coherent Confusions (`figures/top_confusions.png`):** Across 5,713 validation clips, the single most frequent misclassification occurred only 6 times. Nearly all top errors happen between taxonomically close sister species with overlapping vocalizations (e.g., Tanagers `bugtan ↔ paltan1`, Potoos `grepot1 → compot1`, Woodcreepers `spbwoo1 / crcwoo1 ↔ linwoo1`, Wrens `bubwre1 → wbwwre1`).  
* **Long-Tail Data Scarcity (`figures/f1_vs_sample_count.png`):** Species with \>50 training recordings consistently cluster between `0.75` and `0.98` F1. The remaining `0.0` F1 failures come almost exclusively from extreme minority classes (2–9 training samples), mostly non-avian taxa (amphibians/insects with numeric IDs).  
* **Local Validation (`0.9887`) vs. Kaggle Private LB (`0.81480`) — Domain Shift:** Our offline Kaggle Late Submission achieved **0.81480 Private / 0.80439 Public Macro ROC-AUC**, roughly 0.17 lower than our local held-out ROC-AUC. This gap reflects two structural differences:  
  1. **Focal vs. Passive Audio:** `train_audio` contains focal recordings directed at a target bird, whereas `test_soundscapes` are passive field recordings heavy with wind, rain, insects, and distant calls.  
  2. **Single-Label vs. Multi-Label:** Training with Softmax \+ Cross-Entropy assumes one dominant species per 5-second clip, whereas field soundscapes frequently contain multiple simultaneous species or pure background noise. Top leaderboard solutions (`~0.93`) bridge this gap using multi-label `BCEWithLogitsLoss` and iterative pseudo-labeling on `train_soundscapes`.

## 4\. Repository Layout

```
GROUP21_CENG313/
├── README.md
├── requirements.txt
├── .gitignore
├── assignment1_eda_baseline.ipynb   # Assignment 1: EDA and ResNet-18 baseline
├── assignment2_solution.ipynb       # Assignment 2: EfficientNet-B0, ConvNeXt-Tiny, Ensemble & Error Analysis
├── src/
│   ├── __init__.py
│   ├── data.py                      # PyTorch Dataset, audio loading, padding/cropping
│   ├── models.py                    # ResNet-18, EfficientNet-B0, ConvNeXt-Tiny architectures
│   └── engine.py                    # Training (SpecAugment, Mixup), single-crop, chunked & ensemble eval
├── figures/                         # Learning curves, ablation chart, error analysis plots
├── data/                            # NOT committed (Kaggle rules + file size)
└── submissions/                     # Kaggle Late Submission screenshots and logs
```

## 5\. How to Run

1. Join the [BirdCLEF 2025](https://www.kaggle.com/c/birdclef-2025) competition on Kaggle and accept the rules.  
2. Download your `kaggle.json` API token from Kaggle.  
3. Open `assignment1_eda_baseline.ipynb` or `assignment2_solution.ipynb` in Google Colab (GPU runtime recommended; A100/T4 tested).  
4. Upload `kaggle.json` to `/content/` in Colab.  
5. Run all cells. The setup cell clones the repository, downloads and extracts the dataset into `/content/data/`, and executes training, chunked evaluation, ensembling, and error analysis plotting.

For local execution: run `pip install -r requirements.txt`, place the competition data under `data/`, and run the notebooks. Model checkpoints (`*.pth`) and `data/` are excluded via `.gitignore`.

## 6\. Progress Log

| Date | Work |
| :---- | :---- |
| 01/11/2026 | Repository structure created and GitHub organization transfer completed. |
| 02/11/2026 | PyTorch custom dataset, DataLoader, and on-the-fly GPU Mel-spectrogram pipeline implemented. |
| 05/11/2026 | Comprehensive EDA (class distribution, exact durations, background noise, metadata quality) performed. |
| 10/11/2026 | ResNet-18 baseline model trained (10 epochs) and evaluated on 80/20 stratified split. |
| 13/11/2026 | Assignment 1 review and finalization completed. |
| 27/12/2026 | Implemented EfficientNet-B0 with Damped Weighted CE, Label Smoothing, SpecAugment, and CosineAnnealingLR; diagnosed FP16/FocalLoss NaN instability and switched to FP32. |
| 28/12/2026 | Added 5s Chunking \+ Max Pooling evaluation (+9.2% Macro-F1); resolved A100 DataLoader I/O bottleneck; trained ConvNeXt-Tiny \+ Mixup (`0.7989` Macro-F1) and built final ensemble (`0.8044` Macro-F1, `0.9887` Macro ROC-AUC). |
| 29/12/2026 | Ran offline Kaggle Late Submission (`0.81480` Private LB), completed Error Analysis and Ablation Study plots, and finalized Assignment 2 documentation. |

## 7\. Kaggle Submission History

| Date | Model | Evaluation Type | Public Score | Private Score |
| :---- | :---- | :---- | :---: | :---: |
| 2026-11-12 | ResNet-18 Baseline (Single Crop) | 20% Held-Out Val (Accuracy) | 0.6335 | N/A |
| 2026-12-29 | ConvNeXt-Tiny (0.65) \+ EfficientNet-B0 (0.35) Ensemble | 20% Held-Out Val (Macro ROC-AUC) | 0.9887 | N/A |
| 2026-12-29 | **ConvNeXt-Tiny (0.65) \+ EfficientNet-B0 (0.35) Ensemble** | **Kaggle Late Submission (Macro ROC-AUC)** | **0.80439** | **0.81480** |

*Note: Late Submission screenshot is stored under `submissions/`. Top competition solutions on the leaderboard reached `~0.93` Private Macro ROC-AUC using multi-label training and soundscape pseudo-labeling; our focal-only supervised ensemble achieved `0.81480` Private LB without external data or pseudo-labels.*