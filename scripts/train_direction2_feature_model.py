from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FEATURE_FILE = PROJECT_DIR / "data" / "processed" / "train_direction2_features.npz"
DEFAULT_COLUMNS_FILE = PROJECT_DIR / "data" / "processed" / "train_direction2_feature_columns.csv"
DEFAULT_INFO_CSV = PROJECT_DIR / "data" / "processed" / "train_info_folds.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train direction-2 feature models with subject-wise folds.")
    parser.add_argument("--feature-file", type=Path, default=DEFAULT_FEATURE_FILE)
    parser.add_argument("--columns-file", type=Path, default=DEFAULT_COLUMNS_FILE)
    parser.add_argument("--info-csv", type=Path, default=DEFAULT_INFO_CSV)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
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
        default="logreg",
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
        default="all",
    )
    parser.add_argument("--tag", default=None, help="Output tag, for example logreg_spectral.")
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


def build_estimator(args: argparse.Namespace):
    if args.model == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=args.logreg_c,
                        class_weight="balanced",
                        max_iter=args.max_iter,
                        solver="lbfgs",
                        random_state=args.random_state,
                    ),
                ),
            ]
        )

    if args.model == "elasticnet_logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=args.elasticnet_c,
                        class_weight="balanced",
                        max_iter=args.max_iter,
                        penalty="elasticnet",
                        solver="saga",
                        l1_ratio=args.l1_ratio,
                        random_state=args.random_state,
                    ),
                ),
            ]
        )

    if args.model == "svm":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        C=args.svm_c,
                        kernel=args.svm_kernel,
                        gamma="scale",
                        class_weight="balanced",
                        probability=True,
                        cache_size=1000,
                        random_state=args.random_state,
                    ),
                ),
            ]
        )

    if args.model == "linear_svm":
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
                            max_iter=args.max_iter,
                            random_state=args.random_state,
                        ),
                        method="sigmoid",
                        cv=3,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    if args.model == "ridge":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=RidgeClassifier(
                            alpha=args.ridge_alpha,
                            class_weight="balanced",
                        ),
                        method="sigmoid",
                        cv=3,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    if args.model == "lda":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
            ]
        )

    if args.model == "random_forest":
        return RandomForestClassifier(
            n_estimators=args.n_estimators,
            class_weight="balanced_subsample",
            max_features="sqrt",
            min_samples_leaf=2,
            random_state=args.random_state,
            n_jobs=-1,
        )

    if args.model == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=args.n_estimators,
            class_weight="balanced",
            min_samples_leaf=2,
            random_state=args.random_state,
            n_jobs=-1,
        )

    if args.model == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError(
                "xgboost is not installed. Install it with: "
                "python -m pip install xgboost"
            ) from exc

        return XGBClassifier(
            n_estimators=args.n_estimators,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=0.1,
            reg_lambda=5.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=args.random_state,
            n_jobs=-1,
        )

    if args.model == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError(
                "lightgbm is not installed. Install it with: "
                "python -m pip install lightgbm"
            ) from exc

        return LGBMClassifier(
            n_estimators=args.n_estimators,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=-1,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=0.1,
            reg_lambda=5.0,
            class_weight="balanced",
            random_state=args.random_state,
            n_jobs=-1,
            verbose=-1,
        )

    if args.model == "mlp":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        alpha=1e-3,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=20,
                        max_iter=args.max_iter,
                        random_state=args.random_state,
                    ),
                ),
            ]
        )

    raise ValueError(f"Unknown model: {args.model}")


def select_feature_columns(columns: pd.Series, feature_set: str) -> np.ndarray:
    prefixes_by_set = {
        "all": (
            "logbp_",
            "de_",
            "ratio_",
            "bandstat_",
            "faa_",
            "dasm_",
            "rasm_",
            "corr_",
            "cov_",
            "sub_center_",
            "sub_rank_",
        ),
        "spectral": ("logbp_", "de_"),
        "logbp": ("logbp_",),
        "de": ("de_",),
        "asymmetry": ("dasm_", "rasm_"),
        "spectral_asymmetry": ("logbp_", "de_", "dasm_", "rasm_"),
        "enhanced": ("ratio_", "bandstat_", "faa_"),
        "spectral_asymmetry_enhanced": ("logbp_", "de_", "ratio_", "bandstat_", "faa_", "dasm_", "rasm_"),
        "subject_enhanced": ("sub_center_", "sub_rank_"),
        "connectivity": ("corr_", "cov_"),
        "corr": ("corr_",),
        "cov": ("cov_",),
        "no_cov": ("logbp_", "de_", "dasm_", "rasm_", "corr_"),
        "no_connectivity": ("logbp_", "de_", "dasm_", "rasm_"),
    }
    prefixes = prefixes_by_set[feature_set]
    mask = columns.astype(str).str.startswith(prefixes).to_numpy()
    if not mask.any():
        raise ValueError(f"Feature set {feature_set!r} selected no columns.")
    return mask


def apply_top4_per_subject(df: pd.DataFrame, prob_col: str) -> pd.DataFrame:
    out = df.copy()
    out["pred_top4"] = 0
    for _, part in out.groupby(["fold", "subject_id"], sort=False):
        top_idx = part.sort_values(prob_col, ascending=False).head(4).index
        out.loc[top_idx, "pred_top4"] = 1
    return out


def score_trials(df: pd.DataFrame, prob_col: str) -> dict[str, float]:
    pred_05 = (df[prob_col] >= 0.5).astype(int)
    top4_df = apply_top4_per_subject(df, prob_col)
    return {
        "acc_05": accuracy_score(df["Y"], pred_05),
        "bacc_05": balanced_accuracy_score(df["Y"], pred_05),
        "acc_top4": accuracy_score(df["Y"], top4_df["pred_top4"]),
        "bacc_top4": balanced_accuracy_score(df["Y"], top4_df["pred_top4"]),
        "auc": roc_auc_score(df["Y"], df[prob_col]),
    }


def fold_scores(df: pd.DataFrame, prob_col: str) -> pd.DataFrame:
    rows = []
    for fold, part in df.groupby("fold", sort=True):
        row = {"fold": int(fold)}
        row.update(score_trials(part, prob_col))
        rows.append(row)
    return pd.DataFrame(rows)


def group_scores(df: pd.DataFrame, prob_col: str) -> pd.DataFrame:
    rows = []
    for group, part in df.groupby("clinical_group", sort=True):
        row = {"clinical_group": group}
        row.update(score_trials(part, prob_col))
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_to_trial(window_pred: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["subject_id", "clinical_group", "trial_id", "video_id", "Y", "emotion_name", "fold"]
    trial = (
        window_pred.groupby(group_cols, sort=False)
        .agg(prob_pos=("prob_pos", "mean"), n_windows=("window_id", "count"))
        .reset_index()
    )
    trial["y_true"] = trial["Y"].astype(int)
    trial = apply_top4_per_subject(trial, "prob_pos")
    trial["pred_05"] = (trial["prob_pos"] >= 0.5).astype(int)
    return trial


def main() -> None:
    args = parse_args()
    info = pd.read_csv(args.info_csv)
    columns = pd.read_csv(args.columns_file)["feature"]
    with np.load(args.feature_file) as data:
        x = data["features"].astype(np.float32)

    if len(info) != x.shape[0]:
        raise ValueError(f"Feature rows ({x.shape[0]}) do not match info rows ({len(info)}).")
    if len(columns) != x.shape[1]:
        raise ValueError(f"Feature columns ({len(columns)}) do not match feature width ({x.shape[1]}).")

    selected_mask = select_feature_columns(columns, args.feature_set)
    x = x[:, selected_mask]

    y = info["Y"].to_numpy(dtype=np.int64)
    folds = sorted(info["fold"].unique())
    tag = args.tag
    if tag is None:
        tag = args.model if args.feature_set == "all" else f"{args.model}_{args.feature_set}"

    pred_parts = []
    print(f"Feature file: {args.feature_file}")
    print(f"Feature set: {args.feature_set}")
    print(f"Feature shape: {x.shape}")
    print(f"Model: {args.model}")

    for fold in folds:
        train_mask = info["fold"].to_numpy() != fold
        val_mask = info["fold"].to_numpy() == fold
        estimator = build_estimator(args)

        print(f"\nTraining fold {fold}: train={train_mask.sum()}, val={val_mask.sum()}")
        estimator.fit(x[train_mask], y[train_mask])
        prob = estimator.predict_proba(x[val_mask])[:, 1]

        part = info.loc[val_mask].copy()
        part["prob_pos"] = prob
        part["pred_05"] = (part["prob_pos"] >= 0.5).astype(int)
        pred_parts.append(part)

    window_pred = pd.concat(pred_parts, ignore_index=True)
    trial_pred = aggregate_to_trial(window_pred)
    trial_pred["model_name"] = f"direction2_{tag}"
    clipped = np.clip(trial_pred["prob_pos"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    trial_pred["logit"] = np.log(clipped / (1.0 - clipped))
    summary = fold_scores(trial_pred, "prob_pos")
    group_summary = group_scores(trial_pred, "prob_pos")

    out_dir = args.output_root / f"feature_direction2_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    window_file = out_dir / "val_window_predictions.csv"
    trial_file = out_dir / "val_trial_predictions.csv"
    summary_file = out_dir / "trial_summary.csv"
    group_file = out_dir / "clinical_group_summary.csv"
    config_file = out_dir / "config.json"

    window_pred.to_csv(window_file, index=False, encoding="utf-8-sig")
    trial_pred.to_csv(trial_file, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_file, index=False, encoding="utf-8-sig")
    group_summary.to_csv(group_file, index=False, encoding="utf-8-sig")
    config_file.write_text(json.dumps(vars(args), indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print("\n===== Direction-2 feature model summary =====")
    print(summary)
    print("\nMean:")
    print(summary[["acc_05", "bacc_05", "acc_top4", "bacc_top4", "auc"]].mean())
    print("\nClinical group:")
    print(group_summary)

    print("\nSaved outputs:")
    print(window_file)
    print(trial_file)
    print(summary_file)
    print(group_file)
    print(config_file)


if __name__ == "__main__":
    main()
