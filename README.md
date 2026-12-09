# MD-SRNet: A Multi-Domain Subject-Aware Rank Fusion Network for EEG Emotion Recognition

**Yuhang Zhang** (First Author) · Tianyu Fan · Yuwen Li · Hui Yang · Zhimin Zhang\*<br>
\* Corresponding author

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![Conference Poster PO-039](https://img.shields.io/badge/Conference%20Poster-PO--039-405C88)
![National 3rd Prize](https://img.shields.io/badge/National%203rd%20Prize-11th%20BME%20Competition-946419)

**Poster PO-039** · 2026 International Conference on Smart Health and Intelligent Medicine<br>
**National 3rd Prize** · 11th National BME Innovation Design Competition

MD-SRNet distinguishes **positive** from **neutral** emotion in EEG from held-out participants. Five branches score each trial from its waveform, spectral features or channel covariance. Subject-wise rank-constrained fusion (SRCF) combines the five scores by how each branch ranks the trial among the same participant’s eight trials.

![MD-SRNet architecture. A 50-second EEG trial is split into five windows. Five parallel branches feed SRCF, which produces a trial score for thresholding or a subject-wise Top-4 decision.](assets/overview.png)

[Architecture](#architecture) · [OOF results](#oof-results) · [Reproduction](#reproduction) · [Repository layout](#repository-layout)

## Architecture

| Branch | What the branch learns | SRCF weight |
| --- | --- | ---: |
| [TSR-EEGNet](scripts/pretrain_seed_eegnet.py) | Temporal and spatial convolutions on the raw 10-s waveform. A pairwise loss encourages positive windows to score above neutral windows from the same subject. | 0.15 |
| [SASF](scripts/train_direction2_feature_model.py) | Spectral, hemispheric asymmetry and channel-relation features. A calibrated ridge classifier uses their within-subject centered values and ranks. | 0.05 |
| [FBST-DE](scripts/train_fbcnet_like.py) | Band-specific spatial filters and temporal convolutions on differential entropy (DE) across five bands, 30 electrodes and ten 1-s segments. | 0.35 |
| [FBST-LD](scripts/train_fbcnet_like.py) | The same filter-bank architecture with log band power and DE as paired inputs for each band. | 0.20 |
| [RF-TSP](riemann/train_riemann_models.py) | Regularized covariance matrices in five frequency bands. Logistic regression scores their tangent-space coordinates relative to training-fold references. | 0.25 |

**From windows to a decision.** Each branch averages its five window scores into one score per trial. Within a participant, SRCF converts each branch’s eight trial scores to percentile ranks (ascending rank divided by eight, with average ranks for ties). Their weighted sum is the final score. The primary decision uses a threshold of 0.5. The competition’s separate Top-4 rule assigns the four highest-scoring trials to the positive class. Both decisions use the participant’s block of trials. [Rank fusion](fusion/rank_fusion.py) · [Decision rules](fusion/top4_metrics.py)

## OOF results

**60 participants** (40 healthy, 20 depression-related) contributed **480 trials**. Each participant completed four positive and four neutral trials. Clinical group describes the cohort. The prediction target is the emotion elicited by the video.

| Trial-level metric | 10-s EEGNet | MD-SRNet | Reported gain |
| --- | ---: | ---: | ---: |
| Accuracy at 0.5 (`acc_05`) | 70.21 ± 5.78% | **83.13 ± 2.00%** | **+12.92 pp** |
| Global AUC¹ | 79.15 ± 6.80% | **90.21 ± 2.42%** | **+11.06 pp** |
| Mean Subject AUC | 81.98% | **89.01%** | **+7.03 pp** |

¹ MD-SRNet’s Global AUC pools all 480 out-of-fold (OOF) trials. The reported comparison uses the baseline’s **mean fold AUC** of 79.15% (its pooled AUC is 79.13%). Mean Subject AUC gives each participant equal weight. The ± values are sample standard deviations across the five folds, and pp denotes percentage points. [Frozen metrics and weights](experiment_manifests/current_best_stage6_freeze_20260527/current_best_manifest.json)

**Subject-level 5-fold OOF.** Each fold holds out 12 participants and all 96 of their trials. All windows from a participant stay together, preventing the same person’s EEG from appearing on both sides of a training split. The training pipeline uses validation-fold metrics for checkpoint selection, and the reported fusion weights were selected on the combined OOF predictions. The table therefore reports internal development performance. In a separate check, selecting fusion weights on four folds at a time yielded 84.17% Top-4 accuracy on the held-out folds, compared with 85.83% for the frozen weights. [Held-out weight-selection results](experiment_manifests/stage7_followup_20260527/README.md)

## Reproduction

Run the commands from the repository root in **Bash** (Linux or WSL). If you already have the five authorized OOF prediction tables, skip training and [replay SRCF](#4-replay-srcf). With only the source checkout and Python, you can inspect the aggregate results in the freeze manifest.

```bash
python -m json.tool experiment_manifests/current_best_stage6_freeze_20260527/current_best_manifest.json
```

### 1. Install the environment

The two FBST branches use PyTorch. TSR-EEGNet uses TensorFlow/Keras. The repository has no root `requirements.txt`. The install commands use versions from the local Python 3.13 environment, including the TensorFlow version recorded in the ranking run.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.1.3 scipy==1.15.3 pandas==2.2.3 h5py==3.12.1 scikit-learn==1.6.1
python -m pip install torch==2.11.0 tensorflow==2.21.0
```

For fusion replay alone, the first package-install command suffices. The archived neural runs used GPUs. The commands below also permit CPU execution.

### 2. Prepare the training inputs

The original competition recordings and fold assignments require separate, authorized access. The Stage 6 entry points read two files from `data/processed/`. The original raw-to-10-s training exporter and fold map are absent from the tracked source. The [4-s MATLAB builder](scripts/build_train_eegnet_4s_folds.m) documents the raw format and reads the existing fold map for its own sliding-window experiment.

| Required file | Contract |
| --- | --- |
| `train_eegnet_10s_folds.mat` | MATLAB v7.3/HDF5 dataset `X`. The archived shape as read by h5py is `(2400, 1, 2500, 30)` in window, singleton, time, channel order. Use the electrode order in the [feature extractor](scripts/extract_direction2_features.py). |
| `train_info_folds.csv` | One row per window in the **same order as X**. Required columns are `subject_id, clinical_group, trial_id, video_id, window_id, Y, emotion_name, fold`. Each subject has exactly one fold numbered 1–5. Use the original assignments to compare against the table. |

To reconstruct these two files from authorized recordings, follow the original windowing and labeling scheme.

1. Read only `data/raw/train/normal/*.mat` and `data/raw/train/depression/*.mat`. Each subject file contains `EEG_data_neu` and `EEG_data_pos`, each with 30 channels × 50,000 samples at 250 Hz. Use labels 0 (neutral) and 1 (positive).
2. For each subject and channel, compute the mean and sample standard deviation across both recordings, then z-score the signal. Split each recording into four consecutive 50-s video trials and each trial into five non-overlapping 10-s windows. This gives 2,400 windows.
3. Keep trial, video, window and subject identifiers in the metadata. Trial numbering encodes class order in these training files. Pass only EEG-derived inputs to the classifiers. If recovering metadata from an archived window-prediction CSV, align rows by `(subject_id, trial_id, window_id)` before pairing them with the tensor.

### 3. Train the five branches

Keep the following blocks in the same Bash session. `RUN` directs new predictions to a separate output directory, preserving the frozen experiment files. The feature extractor writes the versioned inputs expected by the FBST scripts.

```bash
RUN=outputs/reproduction
D=data/processed

python scripts/extract_direction2_features.py \
  --out-file "$D/train_direction2_features_v2.npz" \
  --columns-file "$D/train_direction2_feature_columns_v2.csv"

python features/subject_centered_features.py \
  --feature-file "$D/train_direction2_features_v2.npz" \
  --columns-file "$D/train_direction2_feature_columns_v2.csv" \
  --out-file "$D/train_direction2_features_v2_subject_enhanced.npz" \
  --out-columns-file "$D/train_direction2_feature_columns_v2_subject_enhanced.csv"
```

**Spectral and covariance branches.** These commands use the frozen feature sets, selection metrics and branch identifiers. The FBST runs below only generate OOF predictions. The original GPU runs also generated test predictions during training, so a retraining run can differ from the archive.

```bash
python scripts/train_direction2_feature_model.py \
  --feature-file "$D/train_direction2_features_v2_subject_enhanced.npz" \
  --columns-file "$D/train_direction2_feature_columns_v2_subject_enhanced.csv" \
  --model ridge --feature-set subject_enhanced --tag ridge_subject_enhanced_v2 --output-root "$RUN"

python scripts/train_fbcnet_like.py --feature-kind de --selection-metric top4 \
  --tag de_all_sf8_h64_top4 --no-predict-test --output-root "$RUN/stage6_fbcnet_like"
python scripts/train_fbcnet_like.py --feature-kind logbp_de --selection-metric top4 \
  --tag logbp_de_all_sf8_h64_top4 --no-predict-test --output-root "$RUN/stage6_fbcnet_like"

python riemann/train_riemann_models.py --model logreg --shrinkage fixed \
  --recompute-cov --cache-file "$RUN/riemann_filterbank_fixed_train_covariances.npz" \
  --tag filterbank_fixed_logreg --output-root "$RUN"
```

**Waveform branch.** TSR-EEGNet starts from random weights. The `--random-init-baseline` switch bypasses SEED pretraining, and `--ranking-loss-weight 1` enables the pairwise objective.

```bash
python scripts/pretrain_seed_eegnet.py --random-init-baseline --freeze-epochs 0 \
  --finetune-lr 0.001 --ranking-loss-weight 1 --ranking-tau 1 --no-require-gpu \
  --output-root "$RUN/stage5_ranking_loss/eegnet_rank_vec_lam1p0_tau1"
```

For the **10-s EEGNet comparison** in the table, install `jupyterlab` and `matplotlib` with pip. Set `PROJECT_DIR` in both notebooks to the checkout path. In the training notebook, point `MAT_FILE` and `INFO_CSV` at the two files under `data/processed/` in step 2. Set `OUT_DIR` to `PROJECT_DIR / "outputs" / "reproduction" / f"eegnet_fold{FOLD_TO_RUN}"` and run once for each fold from 1 to 5. Then run the summary notebook with `OUT_ROOT = PROJECT_DIR / "outputs" / "reproduction"`. [Baseline training](scripts/10s/train_eegnet_fold.ipynb) · [Five-fold summary](scripts/10s/summarize_5fold_results.ipynb)

### 4. Replay SRCF

Use `outputs/reproduction` after the training commands above. To reproduce the reported scores from the original five branch CSVs, change the argument on the first line to `outputs` with those files in the paths listed by the freeze manifest. Each CSV must cover the same 480 trial keys and contain a score (`prob_pos`), the fold, the subject and trial IDs, and a label (`Y` or `y_true`).

```bash
python - outputs/reproduction <<'PY'
import json
import sys
from pathlib import Path

from fusion.rank_fusion import add_subject_normalized_scores, fuse_scores, load_sources, pivot_sources
from fusion.top4_metrics import fold_scores, score_trials

manifest = Path("experiment_manifests/current_best_stage6_freeze_20260527/current_best_manifest.json")
run = json.loads(manifest.read_text(encoding="utf-8"))
root = Path(sys.argv[1])
sources = run["source_predictions"]["oof"]
inputs = [f"{name}={root / Path(path).relative_to('outputs')}" for name, path in sources.items()]
wide, models = pivot_sources(load_sources(inputs))
assert len(wide) == 480 and wide["subject_id"].nunique() == 60 and wide["fold"].nunique() == 5
wide = add_subject_normalized_scores(wide, models)
fusion = run["fusion"]
weights = [fusion["weights"][name] for name in models]
wide["srcf"] = fuse_scores(wide, models, weights, fusion["mode"])

metrics = score_trials(wide, "srcf")
print({key: metrics[key] for key in ("acc_05", "auc", "subject_auc")})
print("Fold SD:", fold_scores(wide, "srcf")[["acc_05", "auc"]].std().to_dict())
PY
```

The archived replay yields `acc_05 = 0.83125`, `auc = 0.90209201` and `subject_auc = 0.89010417`. To write trial-level predictions or a competition Top-4 submission from saved weights, see the [fusion CLI](fusion/apply_rank_fusion.py).

## Repository layout

```text
assets/                 Overview figure used above
scripts/                EEGNet, statistical features and filter-bank CNNs
  10s/                  Training and evaluation notebooks for the 10-s baseline
features/               Subject-centered and within-subject rank features
preprocess/             Subject normalization and Euclidean alignment utilities
riemann/                Filter-bank covariance, tangent features and classifiers
fusion/                 Rank fusion, weight search and trial-level metrics
experiment_manifests/   Frozen runs, weights, metrics and artifact paths
data/                   Local authorized recordings and processed tensors
outputs/                Local predictions, covariance caches and checkpoints
```

**Data handling.** Keep raw EEG, clinical metadata, fold maps and trial-level predictions in private storage. Clear saved notebook outputs containing participant rows before distributing a research checkout. The Stage 6 manifest contains aggregate metrics and fusion coefficients. [Stage 6 manifest](experiment_manifests/current_best_stage6_freeze_20260527/current_best_manifest.json)
