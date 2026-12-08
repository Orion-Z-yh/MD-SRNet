from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from fusion.top4_metrics import (
    EPS,
    apply_topk_per_subject,
    clinical_group_scores,
    fold_scores,
    safe_logit,
    score_trials,
    subject_topk_detail,
    validate_subject_table,
)
from scripts.extract_direction2_features import BANDS, CHANNEL_NAMES


DEFAULT_TRAIN_FEATURE = PROJECT_DIR / "data" / "processed" / "train_direction2_features_v2.npz"
DEFAULT_TRAIN_COLUMNS = PROJECT_DIR / "data" / "processed" / "train_direction2_feature_columns_v2.csv"
DEFAULT_TRAIN_INFO = PROJECT_DIR / "data" / "processed" / "train_info_folds.csv"
DEFAULT_TEST_FEATURE = PROJECT_DIR / "data" / "processed" / "test_direction2_features.npz"
DEFAULT_TEST_COLUMNS = PROJECT_DIR / "data" / "processed" / "test_direction2_feature_columns.csv"
DEFAULT_TEST_INFO = PROJECT_DIR / "data" / "processed" / "test_info_10s.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "outputs" / "stage6_fbcnet_like"
N_TIME_WINDOWS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train an FBCNet-like filter-bank CNN from Direction2 log-power/DE tensors. "
            "It uses subject-fold OOF only and optionally averages fold models on the test set."
        )
    )
    parser.add_argument("--train-feature-file", type=Path, default=DEFAULT_TRAIN_FEATURE)
    parser.add_argument("--train-columns-file", type=Path, default=DEFAULT_TRAIN_COLUMNS)
    parser.add_argument("--train-info-csv", type=Path, default=DEFAULT_TRAIN_INFO)
    parser.add_argument("--test-feature-file", type=Path, default=DEFAULT_TEST_FEATURE)
    parser.add_argument("--test-columns-file", type=Path, default=DEFAULT_TEST_COLUMNS)
    parser.add_argument("--test-info-csv", type=Path, default=DEFAULT_TEST_INFO)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--feature-kind", choices=["logbp", "de", "logbp_de"], default="logbp_de")
    parser.add_argument(
        "--band-set",
        choices=["all", "high", "alpha_beta_gamma", "beta_gamma"],
        default="all",
    )
    parser.add_argument("--spatial-filters", type=int, default=8)
    parser.add_argument("--temporal-kernel", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--selection-metric", choices=["top4", "subject_auc", "auc"], default="top4")
    parser.add_argument("--predict-test", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "cuda":
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def selected_prefixes(feature_kind: str) -> list[str]:
    if feature_kind == "logbp_de":
        return ["logbp", "de"]
    return [feature_kind]


def selected_bands(band_set: str) -> list[str]:
    names_by_set = {
        "all": {band for band, _, _, _ in BANDS},
        "high": {"alpha", "beta", "gamma"},
        "alpha_beta_gamma": {"alpha", "beta", "gamma"},
        "beta_gamma": {"beta", "gamma"},
    }
    names = names_by_set[band_set]
    return [band for band, _, _, _ in BANDS if band in names]


def load_feature_matrix(feature_file: Path, columns_file: Path) -> tuple[np.ndarray, list[str]]:
    with np.load(feature_file) as data:
        features = data["features"].astype(np.float32)
    columns = pd.read_csv(columns_file)["feature"].astype(str).tolist()
    if features.shape[1] != len(columns):
        raise ValueError(f"{feature_file} width {features.shape[1]} does not match {len(columns)} columns.")
    return features, columns


def feature_tensor(
    feature_file: Path,
    columns_file: Path,
    *,
    feature_kind: str,
    band_set: str,
) -> tuple[np.ndarray, list[str]]:
    features, columns = load_feature_matrix(feature_file, columns_file)
    column_to_idx = {name: idx for idx, name in enumerate(columns)}
    prefixes = selected_prefixes(feature_kind)
    bands = selected_bands(band_set)

    blocks = []
    input_names = []
    for band in bands:
        for prefix in prefixes:
            names = [
                f"{prefix}_{channel}_{band}_t{time_idx:02d}"
                for channel in CHANNEL_NAMES
                for time_idx in range(1, N_TIME_WINDOWS + 1)
            ]
            missing = [name for name in names if name not in column_to_idx]
            if missing:
                raise KeyError(f"Missing feature columns, first={missing[0]}")
            idx = [column_to_idx[name] for name in names]
            block = features[:, idx].reshape(features.shape[0], len(CHANNEL_NAMES), N_TIME_WINDOWS)
            blocks.append(block)
            input_names.append(f"{band}_{prefix}")

    x = np.stack(blocks, axis=1).astype(np.float32)
    return x, input_names


def standardize_by_train(
    x_train_all: np.ndarray,
    x_test_all: np.ndarray | None,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    mean = x_train_all[train_mask].mean(axis=(0, 3), keepdims=True)
    std = x_train_all[train_mask].std(axis=(0, 3), keepdims=True)
    std = np.clip(std, 1e-5, None)
    train_scaled = np.nan_to_num((x_train_all - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    test_scaled = None
    if x_test_all is not None:
        test_scaled = np.nan_to_num((x_test_all - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return train_scaled, test_scaled, mean.astype(np.float32), std.astype(np.float32)


class FBCNetLike(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        n_bands: int,
        n_eeg_channels: int,
        spatial_filters: int,
        temporal_kernel: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if in_channels % n_bands != 0:
            raise ValueError("in_channels must be divisible by n_bands for grouped band spatial convolution.")
        out_channels = n_bands * spatial_filters
        padding = temporal_kernel // 2
        self.spatial = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(n_eeg_channels, 1),
            groups=n_bands,
            bias=False,
        )
        self.spatial_bn = nn.BatchNorm2d(out_channels)
        self.temporal_depthwise = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=(1, temporal_kernel),
            padding=(0, padding),
            groups=out_channels,
            bias=False,
        )
        self.temporal_bn = nn.BatchNorm2d(out_channels)
        self.pointwise = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.pointwise_bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.ELU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(out_channels * 2, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.spatial(x)
        x = self.activation(self.spatial_bn(x))
        x = self.temporal_depthwise(x)
        x = self.activation(self.temporal_bn(x))
        x = self.pointwise(x)
        x = self.activation(self.pointwise_bn(x))
        x = x.squeeze(2)
        mean_feat = x.mean(dim=-1)
        logvar_feat = torch.log(torch.var(x, dim=-1, unbiased=False) + 1e-6)
        features = torch.cat([mean_feat, logvar_feat], dim=1)
        return self.classifier(self.dropout(features))


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.int64)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


@torch.no_grad()
def predict_proba(model: nn.Module, x: np.ndarray, *, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    loader = make_loader(x, np.zeros(len(x), dtype=np.int64), batch_size=batch_size, shuffle=False)
    probs = []
    for xb, _ in loader:
        logits = model(xb.to(device))
        probs.append(torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy())
    return np.concatenate(probs).astype(np.float32)


def aggregate_train_trials(window_pred: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["fold", "subject_id", "trial_id"]
    keep_first = ["Y", "clinical_group", "video_id", "emotion_name", "user_id"]
    agg: dict[str, tuple[str, str]] = {"prob_pos": ("prob_pos", "mean")}
    if "window_id" in window_pred.columns:
        agg["n_windows"] = ("window_id", "count")
    for col in keep_first:
        if col in window_pred.columns and col not in group_cols:
            agg[col] = (col, "first")
    trial = window_pred.groupby(group_cols, as_index=False, sort=False).agg(**agg)
    trial["y_true"] = trial["Y"].astype(int)
    trial = apply_topk_per_subject(trial, "prob_pos")
    trial["pred_05"] = (trial["prob_pos"] >= 0.5).astype(int)
    trial["logit"] = safe_logit(trial["prob_pos"].to_numpy(dtype=float))
    return trial


def aggregate_test_trials(window_pred: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["subject_id", "trial_id"]
    keep_first = ["user_id", "video_id", "source_file", "source_parent", "source_format"]
    agg: dict[str, tuple[str, str]] = {"prob_pos": ("prob_pos", "mean")}
    if "window_id" in window_pred.columns:
        agg["n_windows"] = ("window_id", "count")
    for col in keep_first:
        if col in window_pred.columns and col not in group_cols:
            agg[col] = (col, "first")
    trial = window_pred.groupby(group_cols, as_index=False, sort=False).agg(**agg)
    trial = apply_topk_per_subject(trial, "prob_pos")
    trial["pred_05"] = (trial["prob_pos"] >= 0.5).astype(int)
    trial["logit"] = safe_logit(trial["prob_pos"].to_numpy(dtype=float))
    return trial


def metric_for_selection(metrics: dict[str, float], name: str) -> float:
    if name == "top4":
        return metrics["acc_top4"]
    if name == "subject_auc":
        return metrics["subject_auc"]
    if name == "auc":
        return metrics["auc"]
    raise ValueError(name)


def train_one_fold(
    *,
    fold: int,
    args: argparse.Namespace,
    x_train_all: np.ndarray,
    x_test_all: np.ndarray | None,
    y: np.ndarray,
    info: pd.DataFrame,
    input_names: list[str],
    device: torch.device,
    out_dir: Path,
) -> tuple[pd.DataFrame, np.ndarray | None, pd.DataFrame]:
    train_mask = info["fold"].to_numpy() != fold
    val_mask = info["fold"].to_numpy() == fold
    x_scaled, x_test_scaled, mean, std = standardize_by_train(x_train_all, x_test_all, train_mask)
    train_x = x_scaled[train_mask]
    val_x = x_scaled[val_mask]
    train_y = y[train_mask]

    model = FBCNetLike(
        in_channels=x_train_all.shape[1],
        n_bands=len(selected_bands(args.band_set)),
        n_eeg_channels=x_train_all.shape[2],
        spatial_filters=args.spatial_filters,
        temporal_kernel=args.temporal_kernel,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    class_counts = np.bincount(train_y, minlength=2).astype(np.float32)
    class_weights = class_counts.sum() / np.clip(2.0 * class_counts, 1.0, None)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=args.label_smoothing,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = make_loader(train_x, train_y, args.batch_size, shuffle=True)

    best_state = None
    best_score = -math.inf
    best_tuple: tuple[float, float, float] = (-math.inf, -math.inf, -math.inf)
    best_epoch = 0
    wait = 0
    history_rows = []
    epochs = min(args.epochs, 4) if args.smoke_test else args.epochs
    patience = min(args.patience, 3) if args.smoke_test else args.patience

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        val_prob = predict_proba(model, val_x, device=device, batch_size=args.batch_size)
        val_window = info.loc[val_mask].copy()
        val_window["prob_pos"] = val_prob
        val_trial = aggregate_train_trials(val_window)
        metrics = score_trials(val_trial, "prob_pos", "y_true")
        score = metric_for_selection(metrics, args.selection_metric)
        tie_tuple = (metrics["acc_top4"], metrics["subject_auc"], metrics["auc"])
        history_rows.append(
            {
                "fold": int(fold),
                "epoch": int(epoch),
                "loss": float(np.mean(losses)),
                "val_acc_top4": metrics["acc_top4"],
                "val_subject_auc": metrics["subject_auc"],
                "val_auc": metrics["auc"],
                "val_acc_05": metrics["acc_05"],
                "selection_score": score,
                "best_epoch": int(best_epoch),
                "best_score": float(best_score) if best_score > -math.inf else math.nan,
            }
        )
        improved = score > best_score + 1e-6 or (abs(score - best_score) <= 1e-6 and tie_tuple > best_tuple)
        if improved:
            best_score = score
            best_tuple = tie_tuple
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if epoch == 1 or epoch % 20 == 0 or args.smoke_test:
            print(
                f"  epoch={epoch:03d} loss={np.mean(losses):.4f} "
                f"val_top4={metrics['acc_top4']:.4f} subject_auc={metrics['subject_auc']:.4f} "
                f"auc={metrics['auc']:.4f} best={best_score:.4f}@{best_epoch}"
            )
        if wait >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_prob = predict_proba(model, val_x, device=device, batch_size=args.batch_size)
    val_part = info.loc[val_mask].copy()
    val_part["prob_pos"] = val_prob
    val_part["model_name"] = f"fbcnet_like_{args.tag}"
    test_prob = None
    if args.predict_test and x_test_scaled is not None:
        test_prob = predict_proba(model, x_test_scaled, device=device, batch_size=args.batch_size)

    fold_dir = out_dir / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), fold_dir / "best_fbcnet_like.pt")
    np.savez_compressed(fold_dir / "standardizer.npz", mean=mean, std=std, input_names=np.asarray(input_names))
    pd.DataFrame(history_rows).to_csv(fold_dir / "history.csv", index=False, encoding="utf-8-sig")
    print(f"  selected epoch={best_epoch}, best {args.selection_metric}={best_score:.4f}")
    return val_part, test_prob, pd.DataFrame(history_rows)


def validate_test_table(test_trial: pd.DataFrame) -> None:
    if len(test_trial) != 80:
        raise ValueError(f"Expected 80 test trials, got {len(test_trial)}.")
    validate_subject_table(test_trial, require_labels=False)
    counts = test_trial.groupby("subject_id")["pred_top4"].sum()
    bad = counts.loc[counts != 4]
    if not bad.empty:
        raise ValueError(f"Expected 4 top-4 positives per test subject, bad={bad.to_dict()}")


def main() -> None:
    args = parse_args()
    set_seed(args.random_state)
    device = choose_device(args.device)
    if args.smoke_test:
        args.epochs = min(args.epochs, 4)
        args.patience = min(args.patience, 3)

    tag = args.tag or (
        f"{args.feature_kind}_{args.band_set}_"
        f"sf{args.spatial_filters}_h{args.hidden_dim}_"
        f"sel{args.selection_metric}"
    )
    args.tag = tag
    out_dir = args.output_root / f"feature_fbcnet_like_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_info = pd.read_csv(args.train_info_csv)
    test_info = pd.read_csv(args.test_info_csv) if args.predict_test else None
    x_train, input_names = feature_tensor(
        args.train_feature_file,
        args.train_columns_file,
        feature_kind=args.feature_kind,
        band_set=args.band_set,
    )
    x_test = None
    if args.predict_test:
        x_test, test_input_names = feature_tensor(
            args.test_feature_file,
            args.test_columns_file,
            feature_kind=args.feature_kind,
            band_set=args.band_set,
        )
        if test_input_names != input_names:
            raise ValueError("Train/test selected feature order does not match.")
        if test_info is not None and len(test_info) != x_test.shape[0]:
            raise ValueError("Test feature rows do not match test info rows.")

    if len(train_info) != x_train.shape[0]:
        raise ValueError("Train feature rows do not match train info rows.")
    y = train_info["Y"].to_numpy(dtype=np.int64)
    folds = sorted(train_info["fold"].unique())
    if args.smoke_test:
        folds = folds[:1]

    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "input_names": input_names,
        "input_shape": list(x_train.shape[1:]),
        "folds": [int(fold) for fold in folds],
        "device_resolved": str(device),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Output: {out_dir}")
    print(f"Input tensor: train={x_train.shape}, test={None if x_test is None else x_test.shape}")
    print(f"Inputs: {input_names}")
    print(f"Device: {device}")

    val_parts = []
    test_probs = []
    histories = []
    for fold in folds:
        print(f"\nTraining fold {fold}")
        val_part, test_prob, history = train_one_fold(
            fold=int(fold),
            args=args,
            x_train_all=x_train,
            x_test_all=x_test,
            y=y,
            info=train_info,
            input_names=input_names,
            device=device,
            out_dir=out_dir,
        )
        val_parts.append(val_part)
        histories.append(history)
        if test_prob is not None:
            test_probs.append(test_prob)

    window_pred = pd.concat(val_parts, ignore_index=True)
    trial_pred = aggregate_train_trials(window_pred)
    validate_subject_table(trial_pred, y_col="y_true")
    summary = fold_scores(trial_pred, "prob_pos", "y_true")
    group_summary = clinical_group_scores(trial_pred, "prob_pos", "y_true")
    detail = subject_topk_detail(trial_pred, "prob_pos", "y_true")

    window_pred.to_csv(out_dir / "val_window_predictions.csv", index=False, encoding="utf-8-sig")
    trial_pred.to_csv(out_dir / "val_trial_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "trial_summary.csv", index=False, encoding="utf-8-sig")
    if not group_summary.empty:
        group_summary.to_csv(out_dir / "clinical_group_summary.csv", index=False, encoding="utf-8-sig")
    detail.to_csv(out_dir / "subject_top4_detail.csv", index=False, encoding="utf-8-sig")
    pd.concat(histories, ignore_index=True).to_csv(out_dir / "training_history.csv", index=False, encoding="utf-8-sig")

    if args.predict_test and test_info is not None and test_probs:
        test_window = test_info.copy()
        for idx, prob in enumerate(test_probs, start=1):
            test_window[f"prob_fold{idx}"] = prob
        test_window["prob_pos"] = np.mean(np.vstack(test_probs), axis=0)
        test_window["model_name"] = f"fbcnet_like_{tag}"
        test_trial = aggregate_test_trials(test_window)
        validate_test_table(test_trial)
        test_window.to_csv(out_dir / "test_window_predictions.csv", index=False, encoding="utf-8-sig")
        test_trial.to_csv(out_dir / "test_trial_predictions.csv", index=False, encoding="utf-8-sig")

    print("\n===== FBCNet-like summary =====")
    print(summary)
    print("\nMean:")
    print(summary.drop(columns=["fold"], errors="ignore").mean(numeric_only=True).to_string())
    if not group_summary.empty:
        print("\nClinical group:")
        print(group_summary)
    print("\nSaved outputs:")
    print(out_dir / "val_trial_predictions.csv")
    if args.predict_test:
        print(out_dir / "test_trial_predictions.csv")


if __name__ == "__main__":
    main()
