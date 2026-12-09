# Retinal Disease Classification with Domain Generalization

An end-to-end deep learning research project for **retinal disease classification under cross-dataset domain shift**.

This project investigates how retinal disease classification models behave when trained on retinal fundus datasets from different sources and evaluated on an **unseen dataset/domain**.

Rather than relying on a conventional random train-test split from a single dataset, the project explores multiple training strategies, model configurations, and domain generalization approaches to study whether learned representations can transfer across different retinal imaging domains.

The project also includes an interactive **Streamlit application** for exploring the datasets, experimental approaches, model behavior, and predictions.

## Summary

- **Problem:** retinal disease classifiers that score well on their own dataset lose accuracy on images from a different source (device, clinic, population).
- **Setup:** three public fundus datasets (ODIR, RFMiD v1, RFMiD v2) treated as separate domains, harmonized to four classes (Normal, Diabetic Retinopathy, Glaucoma, Cataract). Evaluation is **leave-one-domain-out (LODO)**: train on two datasets, test on the unseen third.
- **Approaches compared:** ResNet-50 baseline (ERM), domain generalization methods (Mixup, CORAL, DANN), and a hybrid method (discriminator-guided adaptive DG combining DANN, Mixup and DRO-style weighting).
- **Key result:** moving from in-domain to unseen-domain testing drops mean AUC by 0.04 to 0.17. DANN recovered most of the gap on RFMiD v2 (mAUC 0.910 → 0.950); on ODIR, the hardest unseen domain, no method went meaningfully above mAUC 0.61.
- **Deliverable:** a multi-page Streamlit app for exploring the datasets, results and per-image predictions.

---

## Overview

Deep learning models for medical image classification often perform well when training and testing data come from the same distribution.

However, real-world medical imaging data can vary considerably due to:

- Different imaging devices
- Different acquisition protocols
- Differences in patient populations
- Different geographic or institutional sources
- Image quality variations
- Dataset-specific characteristics
- Distribution and domain shifts

A model trained on one retinal dataset may therefore struggle when exposed to images from another dataset.

This project focuses on this problem through **Domain Generalization (DG)**.

The main research question is:

> **How well can retinal disease classification models generalize to an unseen retinal dataset when the training data come from multiple different domains?**

---

## Research Objectives

The project was designed to investigate:

- Cross-dataset generalization in retinal disease classification
- The effect of training with multiple retinal datasets
- The performance gap between conventional and cross-domain evaluation
- Whether domain-generalization strategies improve robustness to unseen domains
- The effect of different model approaches under domain shift
- The usefulness of hybrid approaches for improving cross-domain representation learning

---

## Research Setup

The project uses multiple retinal fundus image datasets originating from different domains.

Instead of treating all images as coming from a single homogeneous distribution, each dataset is considered a separate **domain**.

### General Setup

```text
Multiple Retinal Datasets
          │
          ▼
   Data Harmonization
          │
          ▼
   Preprocessing
          │
          ▼
 ┌─────────────────────┐
 │ Different Learning  │
 │      Approaches     │
 └─────────────────────┘
          │
          ├── Baseline Approach
          │
          ├── Cross-Dataset Evaluation
          │
          ├── Domain Generalization
          │
          └── Hybrid Approach
          │
          ▼
   Unseen-Domain Testing
          │
          ▼
   Cross-Domain Analysis
```

---

## Approaches

All models use an ImageNet-pretrained **ResNet-50** (layer1 and layer2 frozen) with a 2048 → 256 → 4 multi-label head, focal BCE loss, linear warm-up plus cosine annealing, a fixed 0.5 decision threshold and seed 42. Validation uses a split of a training domain as an out-of-distribution proxy. Per-run settings are in `configs/`.

| Approach | Held out: ODIR | Held out: RFMiD v1 | Held out: RFMiD v2 |
|---|---|---|---|
| Baseline (ERM) | ✓ | ✓ | ✓ |
| Domain generalization | Mixup | CORAL | DANN |
| Hybrid (DGA-DG) | ✓ (experimental) | ✓ | ✓ |

---

## Results

### In-domain vs unseen domain (baseline)

| Test domain | In-domain mAUC | Unseen-domain (LODO) mAUC | Drop |
|---|---|---|---|
| RFMiD v2 | 0.954 | 0.910 | −0.043 |
| RFMiD v1 | 0.902 | 0.844 | −0.058 |
| ODIR | 0.781 | 0.615 | −0.166 |

### Unseen-domain mAUC by approach

| Held-out domain | Baseline | DG | Hybrid |
|---|---|---|---|
| RFMiD v2 | 0.910 | **0.950** (DANN) | 0.939 |
| RFMiD v1 | 0.844 | **0.850** (CORAL) | 0.836 |
| ODIR | **0.615** | not reported | 0.614 (experimental) |

### Unseen-domain macro F1

| Held-out domain | Baseline | Hybrid |
|---|---|---|
| RFMiD v2 | 0.514 | **0.675** |
| RFMiD v1 | 0.566 | **0.596** |
| ODIR | 0.287 | 0.279 (experimental) |

Source files: `data/metrics/in_domain_results.csv`, `lodo_results.csv`, `comparison_results.csv`, `hybrid_results.csv` and `hybrid_experimental_notes.csv`. mAP was not recorded for the LODO runs (stored as 0.0 in the CSVs).

**Reading the results**

- Domain shift is real and uneven: ODIR is far harder to generalize to than either RFMiD version.
- DG methods helped on the RFMiD targets, most clearly DANN on RFMiD v2.
- The hybrid method did not beat the best single DG method on mAUC, but improved macro F1 over the baseline, which suggests better balance across classes at the fixed threshold.
- The ODIR hybrid result is kept separate as experimental: with limited and imbalanced data it is not yet satisfactory.

Plots (confusion matrices, ROC/PR curves, training curves) are in `assets/`.

---

## Streamlit App

Pages: Home, Research Story & Setup, Dataset Explorer, In-Domain Results, Cross-Domain (LODO) Results, DG vs Hybrid Analysis, Comparison Mode, Live Prediction, and Limitations & Future Work.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The Live Prediction page needs trained weights at the paths listed in `data/metadata/model_registry.json` (`models/<type>/*.pth`). Weights are not committed to this repository; all other pages run from the files included here. Sample images for each domain and class are in `data/samples/`.

---

## Repository Structure

```text
.
├── app.py                 # Streamlit entry point
├── pages/                 # Streamlit pages
├── model_code/            # Baseline, DG (Mixup / CORAL / DANN) and hybrid models
├── utils/                 # Data loading, preprocessing, inference, plots
├── configs/               # Per-run training configuration (baseline, dg, hybrid)
├── data/
│   ├── metadata/          # Class labels, model registry, preprocessing config
│   ├── metrics/           # Result tables used in this README and the app
│   └── samples/           # A few sample images per domain and class
└── assets/                # Confusion matrices, ROC/PR and training curves
```

---

## Limitations

- Limited usable data after harmonization, especially under LODO where one dataset is held out.
- Class scope reduced to four harmonized classes.
- Single seed and fixed 0.5 threshold; no confidence intervals.
- Not a clinical tool and not validated for diagnostic use.

## Next Steps

- Larger and more diverse source domains, especially to improve ODIR generalization.
- Multiple seeds with confidence intervals, and per-class threshold calibration.
- Report mAP for LODO runs and the DG result for the ODIR hold-out.
