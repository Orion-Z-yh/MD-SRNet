from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_direction2_feature_model import build_estimator, select_feature_columns


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_FEATURE = PROJECT_DIR / "data" / "processed" / "train_direction2_features.npz"
DEFAULT_TRAIN_COLUMNS = PROJECT_DIR / "data" / "processed" / "train_direction2_feature_columns.csv"
DEFAULT_TRAIN_INFO = PROJECT_DIR / "data" / "processed" / "train_info_folds.csv"
DEFAULT_TEST_FEATURE = PROJECT_DIR / "data" / "processed" / "test_direction2_features.npz"
DEFAULT_TEST_COLUMNS = PROJECT_DIR / "data" / "processed" / "test_direction2_feature_columns.csv"
DEFAULT_TEST_INFO = PROJECT_DIR / "data" / "processed" / "test_info_10s.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "outputs" / "test_predictions"
EPS = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Direction2 feature model on all train windows and predict test.")
    parser.add_argument("--train-feature-file", type=Path, default=DEFAULT_TRAIN_FEATURE)
    parser.add_argument("--train-columns-file", type=Path, default=DEFAULT_TRAIN_COLUMNS)
    parser.add_argument("--train-info-csv", type=Path, default=DEFAULT_TRAIN_INFO)
    parser.add_argument("--test-feature-file", type=Path, default=DEFAULT_TEST_FEATURE)
    parser.add_argument("--test-columns-file", type=Path, default=DEFAULT_TEST_COLUMNS)
    parser.add_argument("--test-info-csv", type=Path, default=DEFAULT_TEST_INFO)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tag", default=None)
    parser.add_argument(
        "--model",
        choices=[
            "logreg",
            "elasticnet_logreg",
            "svm",
            "linear_svm",
            "ridge",
            "lda",
            "random_forest",
            "extra_trees",
            "xgboost",
            "lightgbm",
            "mlp",
        ],
        default="ridge",
    )
    parser.add_argument(
        "--feature-set",
        choices=[
            "all",
            "spectral",
            "logbp",
            "de",
            "asymmetry",
            "spectral_asymmetry",
            "connectivity",
            "corr",
            "cov",
            "no_cov",
            "no_connectivity",
            "enhanced",
            "spectral_asymmetry_enhanced",
            "subject_enhanced",
        ],
        default="spectral_asymmetry",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--logreg-c", type=float, default=0.1)
    parser.add_argument("--elasticnet-c", type=float, default=0.1)
    parser.add_argument("--l1-ratio", type=float, default=0.2)
    parser.add_argument("--svm-c", type=float, default=1.0)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--svm-kernel", choices=["rbf", "linear"], default="rbf")
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--n-estimators", type=int, default=500)
    return parser.parse_args()


def load_features(feature_file: Path, columns_file: Path) -> tuple[np.ndarray, pd.Series]:
    with np.load(feature_file) as data:
        x = data["features"].astype(np.float32)
    columns = pd.read_csv(columns_file)["feature"].astype(str)
    if x.shape[1] != len(columns):
        raise ValueError(f"Feature width {x.shape[1]} does not match columns {len(columns)} for {feature_file}.")
    return x, columns


def aggregate_test(window_pred: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["subject_id", "trial_id"]
    agg = {"prob_pos": ("prob_pos", "mean")}
    for col in ["user_id", "video_id", "source_file", "source_parent", "source_format"]:
        if col in window_pred.columns:
            agg[col] = (col, "first")
    if "window_id" in window_pred.columns:
        agg["n_windows"] = ("window_id", "count")
    trial = window_pred.groupby(group_cols, as_index=False, sort=False).agg(**agg)
    trial["pred_top4"] = 0
    for _, part in trial.groupby("subject_id", sort=False):
        top_idx = part.sort_values(["prob_pos", "trial_id"], ascending=[False, True]).head(4).index
        trial.loc[top_idx, "pred_top4"] = 1
    clipped = np.clip(trial["prob_pos"].to_numpy(dtype=float), EPS, 1.0 - EPS)
    trial["logit"] = np.log(clipped / (1.0 - clipped))
    return trial


def main() -> None:
    args = parse_args()
    train_info = pd.read_csv(args.train_info_csv)
    test_info = pd.read_csv(args.test_info_csv)
    x_train, train_columns = load_features(args.train_feature_file, args.train_columns_file)
    x_test, test_columns = load_features(args.test_feature_file, args.test_columns_file)
    if not train_columns.equals(test_columns):
        raise ValueError("Train/test feature columns do not match. Re-run extraction with matching code and inputs.")
    if len(train_info) != x_train.shape[0]:
        raise ValueError("Train feature rows do not match train info rows.")
    if len(test_info) != x_test.shape[0]:
        raise ValueError("Test feature rows do not match test info rows.")

    mask = select_feature_columns(train_columns, args.feature_set)
    estimator = build_estimator(args)
    y_train = train_info["Y"].to_numpy(dtype=np.int64)
    print(f"Training {args.model} on all train windows: {x_train[:, mask].shape}")
    estimator.fit(x_train[:, mask], y_train)
    prob = estimator.predict_proba(x_test[:, mask])[:, 1]

    tag = args.tag or f"direction2_{args.model}_{args.feature_set}"
    out_dir = args.output_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    window_pred = test_info.copy()
    window_pred["prob_pos"] = prob
    window_pred["model_name"] = tag
    trial_pred = aggregate_test(window_pred)
    trial_pred["model_name"] = tag

    window_pred.to_csv(out_dir / "test_window_predictions.csv", index=False, encoding="utf-8-sig")
    trial_pred.to_csv(out_dir / "test_trial_predictions.csv", index=False, encoding="utf-8-sig")
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(out_dir / "test_trial_predictions.csv")


if __name__ == "__main__":
    main()
