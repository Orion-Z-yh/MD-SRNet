from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from fusion.top4_metrics import (
    apply_topk_per_subject,
    clinical_group_scores,
    fold_scores,
    score_trials,
    subject_topk_detail,
    validate_subject_table,
)
from riemann.filterbank_cov import DEFAULT_CACHE, DEFAULT_INFO_CSV, DEFAULT_MAT_FILE, extract_covariance_cache
from riemann.tangent_features import fit_reference, tangent_feature_names, tangent_transform


DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "outputs"
DEFAULT_TEST_MAT = PROJECT_DIR / "data" / "processed" / "test_eegnet_10s.mat"
DEFAULT_TEST_INFO = PROJECT_DIR / "data" / "processed" / "test_info_10s.csv"
DEFAULT_TEST_CACHE = PROJECT_DIR / "outputs" / "riemann_filterbank_test_covariances.npz"
EPS = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train filter-bank Riemann tangent-space models.")
    parser.add_argument("--mat-file", type=Path, default=DEFAULT_MAT_FILE)
    parser.add_argument("--info-csv", type=Path, default=DEFAULT_INFO_CSV)
    parser.add_argument("--cache-file", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--test-mat-file", type=Path, default=DEFAULT_TEST_MAT)
    parser.add_argument("--test-info-csv", type=Path, default=DEFAULT_TEST_INFO)
    parser.add_argument("--test-cache-file", type=Path, default=DEFAULT_TEST_CACHE)
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--tag", default="filterbank_riemann")
    parser.add_argument("--model", choices=["all", "logreg", "linear_svm", "ridge", "lda"], default="all")
    parser.add_argument("--logreg-c", type=float, default=0.1)
    parser.add_argument("--svm-c", type=float, default=0.3)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--recompute-cov", action="store_true")
    parser.add_argument("--alignment", choices=["none", "ea"], default="none")
    parser.add_argument("--shrinkage", choices=["ledoit_wolf", "oas", "fixed"], default="oas")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def build_estimator(name: str, args: argparse.Namespace):
    if name == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=args.logreg_c,
                        class_weight="balanced",
                        max_iter=5000,
                        solver="lbfgs",
                        random_state=args.random_state,
                    ),
                ),
            ]
        )
    if name == "linear_svm":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            C=args.svm_c,
                            class_weight="balanced",
                            dual="auto",
                            max_iter=5000,
                            random_state=args.random_state,
                        ),
                        method="sigmoid",
                        cv=3,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if name == "ridge":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=RidgeClassifier(alpha=args.ridge_alpha, class_weight="balanced"),
                        method="sigmoid",
                        cv=3,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if name == "lda":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
            ]
        )
    raise ValueError(f"Unknown model: {name}")


def predict_positive(estimator, x: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(x)[:, 1]
    score = estimator.decision_function(x)
    score = (score - score.mean()) / (score.std() + 1e-8)
    return 1.0 / (1.0 + np.exp(-score))


def aggregate_to_trial(window_pred: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["subject_id", "trial_id"]
    if "fold" in window_pred.columns:
        group_cols.append("fold")
    keep = [col for col in ["Y", "clinical_group", "video_id", "emotion_name"] if col in window_pred.columns]
    agg = {"prob_pos": ("prob_pos", "mean")}
    if "window_id" in window_pred.columns:
        agg["n_windows"] = ("window_id", "count")
    for col in ["user_id", "source_file", "source_parent", "source_format"]:
        if col in window_pred.columns:
            keep.append(col)
    for col in keep:
        if col not in group_cols:
            agg[col] = (col, "first")
    trial = window_pred.groupby(group_cols, as_index=False, sort=False).agg(**agg)
    if "Y" in trial.columns:
        trial["y_true"] = trial["Y"].astype(int)
    trial = apply_topk_per_subject(trial, "prob_pos")
    trial["pred_05"] = (trial["prob_pos"] >= 0.5).astype(int)
    clipped = np.clip(trial["prob_pos"].to_numpy(dtype=float), EPS, 1.0 - EPS)
    trial["logit"] = np.log(clipped / (1.0 - clipped))
    return trial


def save_outputs(out_dir: Path, window_pred: pd.DataFrame, trial_pred: pd.DataFrame, config: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    window_pred.to_csv(out_dir / "val_window_predictions.csv", index=False, encoding="utf-8-sig")
    trial_pred.to_csv(out_dir / "val_trial_predictions.csv", index=False, encoding="utf-8-sig")
    fold_scores(trial_pred, "prob_pos", "y_true").to_csv(out_dir / "trial_summary.csv", index=False, encoding="utf-8-sig")
    clinical_group_scores(trial_pred, "prob_pos", "y_true").to_csv(
        out_dir / "clinical_group_summary.csv", index=False, encoding="utf-8-sig"
    )
    subject_topk_detail(trial_pred, "prob_pos", "y_true").to_csv(
        out_dir / "subject_top4_detail.csv", index=False, encoding="utf-8-sig"
    )
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def save_test_outputs(out_dir: Path, window_pred: pd.DataFrame, trial_pred: pd.DataFrame, config: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    window_pred.to_csv(out_dir / "test_window_predictions.csv", index=False, encoding="utf-8-sig")
    trial_pred.to_csv(out_dir / "test_trial_predictions.csv", index=False, encoding="utf-8-sig")
    (out_dir / "test_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def train_model(
    model_name: str,
    covariances: np.ndarray,
    band_names: list[str],
    info: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    y = info["Y"].to_numpy(dtype=np.int64)
    pred_parts = []
    feature_names_written = False
    folds = sorted(info["fold"].unique())
    if args.smoke_test:
        folds = folds[:1]
    for fold in folds:
        train_mask = info["fold"].to_numpy() != fold
        val_mask = info["fold"].to_numpy() == fold
        references = fit_reference(covariances, train_mask)
        x_train = tangent_transform(covariances[train_mask], references)
        x_val = tangent_transform(covariances[val_mask], references)
        estimator = build_estimator(model_name, args)
        print(f"training {model_name} fold={fold} train={x_train.shape} val={x_val.shape}")
        estimator.fit(x_train, y[train_mask])
        prob = predict_positive(estimator, x_val)
        try:
            auc = roc_auc_score(y[val_mask], prob)
        except ValueError:
            auc = float("nan")
        print(f"  fold={fold} window_auc={auc:.4f}")
        part = info.loc[val_mask].copy()
        part["prob_pos"] = prob
        part["model_name"] = f"riemann_{model_name}"
        pred_parts.append(part)

        if not feature_names_written:
            names = tangent_feature_names(band_names, covariances.shape[-1])
            out_dir = args.output_root / f"feature_riemann_{args.tag}_{model_name}"
            out_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"feature": names}).to_csv(out_dir / "tangent_feature_columns.csv", index=False, encoding="utf-8-sig")
            feature_names_written = True

    window_pred = pd.concat(pred_parts, ignore_index=True)
    trial_pred = aggregate_to_trial(window_pred)
    validate_subject_table(trial_pred, y_col="y_true")
    out_dir = args.output_root / f"feature_riemann_{args.tag}_{model_name}"
    save_outputs(
        out_dir,
        window_pred,
        trial_pred,
        {
            **vars(args),
            "model_name": model_name,
            "band_names": band_names,
            "covariance_shape": list(covariances.shape),
            "metrics": score_trials(trial_pred, "prob_pos", "y_true"),
        },
    )
    print(f"saved {out_dir / 'val_trial_predictions.csv'}")


def predict_test_model(
    model_name: str,
    train_covariances: np.ndarray,
    test_covariances: np.ndarray,
    band_names: list[str],
    train_info: pd.DataFrame,
    test_info: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    y = train_info["Y"].to_numpy(dtype=np.int64)
    train_mask = np.ones(len(train_info), dtype=bool)
    references = fit_reference(train_covariances, train_mask)
    x_train = tangent_transform(train_covariances, references)
    x_test = tangent_transform(test_covariances, references)
    estimator = build_estimator(model_name, args)
    print(f"training final {model_name}: train={x_train.shape}, test={x_test.shape}")
    estimator.fit(x_train, y)
    prob = predict_positive(estimator, x_test)
    window_pred = test_info.copy()
    window_pred["prob_pos"] = prob
    window_pred["model_name"] = f"riemann_{model_name}"
    trial_pred = aggregate_to_trial(window_pred)
    trial_pred["model_name"] = f"riemann_{model_name}"
    out_dir = args.output_root / f"feature_riemann_{args.tag}_{model_name}"
    save_test_outputs(
        out_dir,
        window_pred,
        trial_pred,
        {
            **vars(args),
            "model_name": model_name,
            "band_names": band_names,
            "train_covariance_shape": list(train_covariances.shape),
            "test_covariance_shape": list(test_covariances.shape),
        },
    )
    print(f"saved {out_dir / 'test_trial_predictions.csv'}")


def main() -> None:
    args = parse_args()
    if args.recompute_cov or not args.cache_file.exists():
        extract_covariance_cache(
            args.mat_file,
            args.info_csv,
            args.cache_file,
            shrinkage=args.shrinkage,
            alignment=args.alignment,
        )
    if args.predict_test and (args.recompute_cov or not args.test_cache_file.exists()):
        extract_covariance_cache(
            args.test_mat_file,
            args.test_info_csv,
            args.test_cache_file,
            shrinkage=args.shrinkage,
            alignment=args.alignment,
        )
    info = pd.read_csv(args.info_csv)
    with np.load(args.cache_file, allow_pickle=True) as data:
        covariances = data["covariances"].astype(np.float32)
        band_names = [str(x) for x in data["band_names"].tolist()]
    if len(info) != covariances.shape[0]:
        raise ValueError(f"Info rows ({len(info)}) do not match covariance rows ({covariances.shape[0]}).")

    test_info = None
    test_covariances = None
    if args.predict_test:
        test_info = pd.read_csv(args.test_info_csv)
        with np.load(args.test_cache_file, allow_pickle=True) as data:
            test_covariances = data["covariances"].astype(np.float32)
        if len(test_info) != test_covariances.shape[0]:
            raise ValueError(
                f"Test info rows ({len(test_info)}) do not match test covariance rows ({test_covariances.shape[0]})."
            )

    models = ["logreg", "linear_svm", "ridge", "lda"] if args.model == "all" else [args.model]
    for model_name in models:
        train_model(model_name, covariances, band_names, info, args)
        if args.predict_test:
            assert test_info is not None and test_covariances is not None
            predict_test_model(model_name, covariances, test_covariances, band_names, info, test_info, args)


if __name__ == "__main__":
    main()
