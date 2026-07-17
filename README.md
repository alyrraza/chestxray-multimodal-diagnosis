# Chest X-Ray Multi-Model Diagnosis & Explainability

A research project comparing **vision-language models (Microsoft BioViL-T)** against
**general-purpose pretrained CNNs (torchxrayvision DenseNet/ResNet)** for multi-label
disease classification on the **NIH ChestX-ray14** dataset, ending in a weakly-supervised
localization + saliency-heatmap explainability demo.

This was my first deep learning research project, done independently over several
months. It is presented here exactly as it happened — including the approaches that
failed and why — because the debugging path is the most useful part of the story.

![Saliency heatmap demo](assets/images/saliency_heatmap_panel.png)
*Top-5 disease prediction → gradient-saliency heatmap → bounding-box overlap check, on a held-out test X-ray.*

## Motivation

[ChestX-ray14](https://arxiv.org/abs/2506.04353) (Wang et al., NIH) is one of the
largest public chest X-ray benchmarks: 112,120 frontal-view images from 32,717
patients, weakly labeled for 14 thoracic diseases by mining radiology reports with
NLP, with a small subset (984 images) manually annotated with disease bounding boxes.
It's a genuinely hard dataset — noisy weak labels, heavy class imbalance, and very
sparse localization ground truth.

The goal of this project was to answer a practical question: **for this kind of
dataset, does a domain-specific vision-language model actually outperform a
general-purpose pretrained CNN?** The honest answer, after nine experiments, was no —
and figuring out *why* is most of what this repo documents.

## Results at a glance

| Metric | Value |
|---|---|
| Best model | ResNet-50 (torchxrayvision, `weights="all"`), per-class Youden's-J thresholds |
| Test AUC-ROC (per class) | 0.56 – 0.93 (mean ≈ 0.73) |
| DenseNet-121 (CBAM) classifier | Test F1 0.07 – 0.40 depending on class |
| Localization (gradient saliency vs. bbox) | IoU 0.46, CNR 0.80 on evaluated Cardiomegaly case |

![ROC curves per pathology](assets/images/roc_curves_resnet50.png)

## What's in this repo

```
notebooks/
  01_preprocessing.ipynb              # NIH data loading, multi-label vectors, stratified split, class-imbalance handling
  02_experiments_comparison.ipynb     # All 9 approaches tried (BioViL-T x6, torchxrayvision x3) with real metrics
  03_final_model_explainability.ipynb # Final DenseNet+CBAM classifier + top-5 disease saliency-heatmap demo
assets/images/                        # Result figures (ROC curves, saliency panel, loss curves, etc.)
docs/references/                      # NIH ChestX-ray8/14 paper + dataset README
BBox_List_2017.csv                    # NIH's 984-image bounding-box annotation subset
```

The notebooks are curated from the original research notebooks: all code, metrics,
and images are real and were actually produced during the project — nothing here was
re-run or fabricated for presentation. No GPU or the full 45GB image set is bundled
in this repo (see **Reproducing** below).

## The experiments (short version)

Nine approaches were tried, in order:

1–2. **BioViL-T via HuggingFace** (`microsoft/BiomedVLP-BioViL-T`) — two attempts, both failed to train (shape/compatibility issues, then a broken model-load with a smaller subset).
3. **BioViL-T + combined BCE/GIoU loss**, RGB 512×512 — suspiciously high classification metrics (F1 0.94) but the localization head failed almost completely (IoU 0.09) — flagged as likely overfitting on only 88 bbox-labeled samples, not a real result.
4. **`WeightedRandomSampler` + Focal Loss** — collapsed to near-random (AUC 0.53).
5–7. **Microsoft's own `hi-ml-multimodal` BioViL-T library** (not HuggingFace) — patch-based training, LoRA adapters, iterative multi-label stratification — all landed at or near AUC ≈ 0.50, i.e. random. This is what led to the key insight: **BioViL-T is built for temporal (longitudinal) X-ray pairs; this dataset is single-timepoint (spatial), so the architecture doesn't fit the task.**
8–9. **Pivot to `torchxrayvision`** (general CXR-pretrained DenseNet-121 / ResNet-50) — the DenseNet run reached a well-calibrated high-recall screening profile; the ResNet-50 run with per-class threshold tuning produced the best and most consistent results of the project (mean AUC ≈ 0.73).

Full code, real metrics, and the reasoning behind each pivot are in
[`notebooks/02_experiments_comparison.ipynb`](notebooks/02_experiments_comparison.ipynb).

## Lessons learned

- **A domain-pretrained model isn't automatically better.** BioViL-T's pretraining
  objective (temporal report grounding) didn't match this single-image classification
  task, and it consistently lost to generic ImageNet/multi-dataset CNNs.
- **Architecture-task mismatch can look like a training bug.** It took five failed
  experiments — not one — to identify BioViL-T's temporal design as the actual root
  cause, rather than the loss function, sampler, or learning rate.
- **Naive oversampling can collapse a classifier** toward always predicting positive;
  fixed per-class oversampling targets and careful stratification worked better than
  a blanket `WeightedRandomSampler`.
- **Threshold calibration is a first-class decision**, not an afterthought — the same
  trained DenseNet went from "high-recall-only screening tool" to a far more balanced
  classifier purely by switching from generic pretrained thresholds to per-class
  Youden's-J thresholds tuned on held-out data.
- **Don't trust one headline metric in a multi-task setup** — a 0.94 F1 classification
  score meant nothing once the paired localization metric (on only 88 labeled samples)
  showed the model wasn't actually learning anything spatially grounded.

## Explainability demo

The final notebook (`03_final_model_explainability.ipynb`) wraps the DenseNet
classifier with a CBAM attention head and a gradient-saliency explainability layer:
given one X-ray, it predicts the top-5 most likely diseases and generates a
heatmap for each via input-gradient saliency (not a trained detector — a label-free,
post-hoc signal), then checks agreement with NIH's ground-truth bounding boxes using
IoU and Contrast-to-Noise Ratio where available.

This is the closest thing in the project to an "agent" — no LLM or tool-calling is
involved, it's a deterministic inference + saliency script — but it's a genuine
image-in / ranked-diagnosis-and-heatmap-out pipeline.

## Tech stack

`PyTorch` · `torchxrayvision` · `transformers` + `peft` (LoRA) · `hi-ml-multimodal`
(Microsoft BioViL-T) · `scikit-learn` · `iterative-stratification` · `pandas` /
`numpy` · `matplotlib` / `seaborn` · `OpenCV` · `kagglehub`

## Reproducing

The full NIH ChestX-ray14 image set (~45GB) is not bundled here — pull it via
`kagglehub` (see `notebooks/01_preprocessing.ipynb`, cell 1) or directly from
[Kaggle](https://www.kaggle.com/datasets/nih-chest-xrays/data). Training the
CNN baselines used a single T14/T4-class GPU; the notebooks are not designed to
run end-to-end on CPU.

```bash
pip install -r requirements.txt
```

## Disclaimer

This is a research and learning project, **not a validated clinical tool**. Metrics,
thresholds, and localization results here are exploratory and should not be used for
diagnosis or any clinical decision-making.

## References

- Wang et al., *ChestX-ray8: Hospital-Scale Chest X-Ray Database and Benchmarks on
  Weakly-Supervised Classification and Localization of Common Thorax Diseases* — see
  [`docs/references/`](docs/references/).
- Boecking et al., *Making the Most of Text Semantics to Improve Biomedical Vision-Language
  Processing* (BioViL-T), Microsoft Research.
- Cohen et al., [`torchxrayvision`](https://github.com/mlmed/torchxrayvision).
