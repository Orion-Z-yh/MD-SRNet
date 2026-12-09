from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
except ImportError:
    def accuracy_score(y_true, y_pred) -> float:
        y_true_arr = np.asarray(y_true, dtype=int)
        y_pred_arr = np.asarray(y_pred, dtype=int)
        if y_true_arr.shape[0] == 0:
            return math.nan
        return float(np.mean(y_true_arr == y_pred_arr))

    def balanced_accuracy_score(y_true, y_pred) -> float:
        y_true_arr = np.asarray(y_true, dtype=int)
        y_pred_arr = np.asarray(y_pred, dtype=int)
        labels = np.unique(y_true_arr)
        if labels.size == 0:
            return math.nan
        recalls = []
        for label in labels:
            mask = y_true_arr == label
            recalls.append(float(np.mean(y_pred_arr[mask] == label)))
        return float(np.mean(recalls))

    def roc_auc_score(y_true, y_score) -> float:
        y_true_arr = np.asarray(y_true, dtype=int)
        y_score_arr = np.asarray(y_score, dtype=float)
        labels = np.unique(y_true_arr)
        if labels.size < 2:
            raise ValueError("Only one class present in y_true. ROC AUC score is not defined.")
        pos = y_score_arr[y_true_arr == 1]
        neg = y_score_arr[y_true_arr == 0]
        if pos.size == 0 or neg.size == 0:
            raise ValueError("Only one class present in y_true. ROC AUC score is not defined.")
        diff = pos[:, None] - neg[None, :]
        return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)

    def f1_score(y_true, y_pred, zero_division=0) -> float:
        y_true_arr = np.asarray(y_true, dtype=int)
        y_pred_arr = np.asarray(y_pred, dtype=int)
        true_positive = int(((y_true_arr == 1) & (y_pred_arr == 1)).sum())
        false_positive = int(((y_true_arr == 0) & (y_pred_arr == 1)).sum())
        false_negative = int(((y_true_arr == 1) & (y_pred_arr == 0)).sum())
        denominator = 2 * true_positive + false_positive + false_negative
        if denominator == 0:
            return float(zero_division)
        return float(2 * true_positive / denominator)


EPS = 1e-6
DEFAULT_TOP_K = 4
DEFAULT_TRIALS_PER_SUBJECT = 8
DEFAULT_POSITIVES_PER_SUBJECT = 4


def y_column(df: pd.DataFrame) -> str | None:
    if "y_true" in df.columns:
        return "y_true"
    if "Y" in df.columns:
        return "Y"
    return None


def score_group_cols(df: pd.DataFrame) -> list[str]:
    return ["fold", "subject_id"] if "fold" in df.columns else ["subject_id"]


def safe_logit(prob: np.ndarray | pd.Series, eps: float = EPS) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def validate_subject_table(
    df: pd.DataFrame,
    *,
    y_col: str | None = None,
    id_cols: Iterable[str] | None = None,
    expected_trials: int = DEFAULT_TRIALS_PER_SUBJECT,
    expected_positives: int = DEFAULT_POSITIVES_PER_SUBJECT,
    require_labels: bool = True,
) -> None:
    """Validate one row per trial and subject-wise 4/8 prior.

    This is intentionally strict for OOF validation tables. For test tables,
    pass require_labels=False.
    """
    if "subject_id" not in df.columns or "trial_id" not in df.columns:
        raise ValueError("Prediction table must contain subject_id and trial_id.")

    if id_cols is None:
        id_cols = score_group_cols(df) + ["trial_id"]
    id_cols = list(id_cols)

    if df.duplicated(id_cols).any():
        dup = df.loc[df.duplicated(id_cols, keep=False), id_cols].head(5)
        raise ValueError(f"Duplicate rows for {id_cols}: {dup.to_dict(orient='records')}")

    group_cols = score_group_cols(df)
    trial_counts = df.groupby(group_cols, sort=False)["trial_id"].nunique()
    bad_counts = trial_counts.loc[trial_counts != expected_trials]
    if not bad_counts.empty:
        raise ValueError(
            f"Expected {expected_trials} trials per subject block; bad blocks: "
            f"{bad_counts.head(5).to_dict()}"
        )

    if "fold" in df.columns:
        subject_fold_counts = df.groupby("subject_id")["fold"].nunique()
        leaked = subject_fold_counts.loc[subject_fold_counts > 1]
        if not leaked.empty:
            raise ValueError(f"Subject leakage across folds: {leaked.head(5).to_dict()}")

    if y_col is None:
        y_col = y_column(df)
    if y_col is None:
        if require_labels:
            raise ValueError("No y_true or Y column found.")
        return

    y = pd.to_numeric(df[y_col], errors="raise").astype(int)
    positives = y.groupby([df[col] for col in group_cols], sort=False).sum()
    bad_pos = positives.loc[positives != expected_positives]
    if not bad_pos.empty:
        raise ValueError(
            f"Expected {expected_positives} positives per subject block; bad blocks: "
            f"{bad_pos.head(5).to_dict()}"
        )


def apply_topk_per_subject(
    df: pd.DataFrame,
    score_col: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    pred_col: str = "pred_top4",
) -> pd.DataFrame:
    out = df.copy()
    out[pred_col] = 0
    sort_cols = [score_col]
    ascending = [False]
    if "trial_id" in out.columns:
        sort_cols.append("trial_id")
        ascending.append(True)
    for _, part in out.groupby(score_group_cols(out), sort=False):
        top_idx = part.sort_values(sort_cols, ascending=ascending).head(top_k).index
        out.loc[top_idx, pred_col] = 1
    return out


def pairwise_ranking_accuracy(df: pd.DataFrame, score_col: str, y_col: str | None = None) -> float:
    if y_col is None:
        y_col = y_column(df)
    if y_col is None:
        raise ValueError("No y_true or Y column found.")

    correct = 0.0
    total = 0
    for _, part in df.groupby(score_group_cols(df), sort=False):
        y = part[y_col].to_numpy(dtype=int)
        scores = part[score_col].to_numpy(dtype=float)
        pos_scores = scores[y == 1]
        neg_scores = scores[y == 0]
        if len(pos_scores) == 0 or len(neg_scores) == 0:
            continue
        diff = pos_scores[:, None] - neg_scores[None, :]
        correct += float((diff > 0).sum()) + 0.5 * float((diff == 0).sum())
        total += diff.size
    return float(correct / total) if total else math.nan


def subject_ranking_auc(df: pd.DataFrame, score_col: str, y_col: str | None = None) -> float:
    if y_col is None:
        y_col = y_column(df)
    if y_col is None:
        raise ValueError("No y_true or Y column found.")

    values: list[float] = []
    for _, part in df.groupby(score_group_cols(df), sort=False):
        y = part[y_col].to_numpy(dtype=int)
        if len(np.unique(y)) < 2:
            continue
        values.append(float(roc_auc_score(y, part[score_col].to_numpy(dtype=float))))
    return float(np.mean(values)) if values else math.nan


def score_trials(df: pd.DataFrame, score_col: str, y_col: str | None = None) -> dict[str, float]:
    if y_col is None:
        y_col = y_column(df)
    if y_col is None:
        raise ValueError("No y_true or Y column found.")

    y = df[y_col].to_numpy(dtype=int)
    scores = df[score_col].to_numpy(dtype=float)
    pred_05 = (scores >= 0.5).astype(int)
    topk_df = apply_topk_per_subject(df, score_col)
    try:
        auc = float(roc_auc_score(y, scores))
    except ValueError:
        auc = math.nan
    return {
        "n_rows": float(len(df)),
        "n_subject_blocks": float(df.groupby(score_group_cols(df), sort=False).ngroups),
        "acc_05": float(accuracy_score(y, pred_05)),
        "bacc_05": float(balanced_accuracy_score(y, pred_05)),
        "f1_05": float(f1_score(y, pred_05, zero_division=0)),
        "acc_top4": float(accuracy_score(y, topk_df["pred_top4"].to_numpy(dtype=int))),
        "bacc_top4": float(balanced_accuracy_score(y, topk_df["pred_top4"].to_numpy(dtype=int))),
        "f1_top4": float(
            f1_score(y, topk_df["pred_top4"].to_numpy(dtype=int), zero_division=0)
        ),
        "auc": auc,
        "subject_auc": subject_ranking_auc(df, score_col, y_col),
        "pairwise_rank_acc": pairwise_ranking_accuracy(df, score_col, y_col),
    }


def fold_scores(df: pd.DataFrame, score_col: str, y_col: str | None = None) -> pd.DataFrame:
    if "fold" not in df.columns:
        return pd.DataFrame([{**score_trials(df, score_col, y_col)}])
    rows = []
    for fold, part in df.groupby("fold", sort=True):
        row = {"fold": int(fold)}
        row.update(score_trials(part, score_col, y_col))
        rows.append(row)
    return pd.DataFrame(rows)


def clinical_group_scores(df: pd.DataFrame, score_col: str, y_col: str | None = None) -> pd.DataFrame:
    if "clinical_group" not in df.columns:
        return pd.DataFrame()
    rows = []
    for clinical_group, part in df.groupby("clinical_group", sort=True):
        row = {"clinical_group": clinical_group}
        row.update(score_trials(part, score_col, y_col))
        rows.append(row)
    return pd.DataFrame(rows)


def subject_topk_detail(
    df: pd.DataFrame,
    score_col: str,
    y_col: str | None = None,
    *,
    top_k: int = DEFAULT_TOP_K,
) -> pd.DataFrame:
    if y_col is None:
        y_col = y_column(df)
    ranked = apply_topk_per_subject(df, score_col, top_k=top_k)
    rows = []
    for keys, part in ranked.groupby(score_group_cols(ranked), sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_values = dict(zip(score_group_cols(ranked), keys, strict=False))
        selected = part.loc[part["pred_top4"] == 1].sort_values(score_col, ascending=False)
        row = {
            **key_values,
            "selected_trials": "|".join(selected["trial_id"].astype(str)),
            "selected_scores": "|".join(f"{v:.8g}" for v in selected[score_col].to_numpy(dtype=float)),
        }
        if "clinical_group" in part.columns:
            row["clinical_group"] = part["clinical_group"].iloc[0]
        if y_col is not None:
            row["true_positive_selected"] = int(selected[y_col].sum())
            row["top4_correct_trials"] = int((selected[y_col].to_numpy(dtype=int) == 1).sum())
            row["block_acc_top4"] = float((part[y_col].to_numpy(dtype=int) == part["pred_top4"].to_numpy(dtype=int)).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_window_to_trial(window_df: pd.DataFrame, prob_col: str = "prob_pos") -> pd.DataFrame:
    keep_first = ["Y", "y_true", "clinical_group", "video_id", "emotion_name", "fold"]
    group_cols = score_group_cols(window_df) + ["trial_id"]
    agg: dict[str, tuple[str, str]] = {prob_col: (prob_col, "mean")}
    for col in keep_first:
        if col in window_df.columns and col not in group_cols:
            agg[col] = (col, "first")
    if "window_id" in window_df.columns:
        agg["n_windows"] = ("window_id", "count")
    return window_df.groupby(group_cols, as_index=False, sort=False).agg(**agg)


def write_metric_bundle(prefix: Path, pred: pd.DataFrame, score_col: str, y_col: str | None = None) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(prefix.with_name(prefix.name + "_trial_predictions.csv"), index=False, encoding="utf-8-sig")
    fold_scores(pred, score_col, y_col).to_csv(
        prefix.with_name(prefix.name + "_fold_summary.csv"), index=False, encoding="utf-8-sig"
    )
    group = clinical_group_scores(pred, score_col, y_col)
    if not group.empty:
        group.to_csv(prefix.with_name(prefix.name + "_group_summary.csv"), index=False, encoding="utf-8-sig")
    subject_topk_detail(pred, score_col, y_col).to_csv(
        prefix.with_name(prefix.name + "_subject_top4_detail.csv"), index=False, encoding="utf-8-sig"
    )
