from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from fusion.top4_metrics import EPS, safe_logit, score_group_cols, validate_subject_table, y_column


META_CANDIDATES = ["subject_id", "user_id", "trial_id", "video_id", "fold", "y_true", "Y", "clinical_group"]


def slugify(text: str) -> str:
    text = text.replace("\\", "/")
    text = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_").lower()
    return text[:96] or "model"


def parse_prediction_arg(text: str) -> tuple[str, Path]:
    if "=" in text:
        name, path = text.split("=", 1)
        return slugify(name), Path(path)
    path = Path(text)
    name = path.parent.name if path.name == "val_trial_predictions.csv" else path.stem
    return slugify(name), path


def detect_prob_column(df: pd.DataFrame) -> str:
    for col in ("prob_pos", "prob", "score"):
        if col in df.columns:
            return col
    raise ValueError("Prediction file must contain one of: prob_pos, prob, score.")


def load_prediction_source(path: Path, model_name: str, prob_col: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "subject_id" not in df.columns and "user_id" in df.columns:
        df = df.rename(columns={"user_id": "subject_id"})
        df["user_id"] = df["subject_id"]
    if prob_col is None:
        prob_col = detect_prob_column(df)
    required = {"subject_id", "trial_id", prob_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    out_cols = ["subject_id", "trial_id"]
    for col in ("user_id", "video_id", "fold", "Y", "y_true", "clinical_group"):
        if col in df.columns:
            out_cols.append(col)
    out = df[out_cols + [prob_col]].copy()
    if "y_true" not in out.columns and "Y" in out.columns:
        out["y_true"] = out["Y"].astype(int)
    out["model_name"] = model_name
    out["prob"] = pd.to_numeric(out[prob_col], errors="raise").clip(EPS, 1.0 - EPS)
    if "logit" in df.columns:
        out["logit"] = pd.to_numeric(df["logit"], errors="raise")
    else:
        out["logit"] = safe_logit(out["prob"])

    id_cols = score_group_cols(out) + ["trial_id"]
    if out.duplicated(id_cols).any():
        raise ValueError(f"Duplicate trial rows in {path} for {id_cols}.")
    return out.drop(columns=[prob_col], errors="ignore")


def load_sources(prediction_args: list[str]) -> pd.DataFrame:
    parts = []
    seen: set[str] = set()
    for item in prediction_args:
        model_name, path = parse_prediction_arg(item)
        if model_name in seen:
            suffix = 2
            base = model_name
            while f"{base}_{suffix}" in seen:
                suffix += 1
            model_name = f"{base}_{suffix}"
        seen.add(model_name)
        parts.append(load_prediction_source(path, model_name))
    if not parts:
        raise ValueError("At least one --prediction source is required.")
    return pd.concat(parts, ignore_index=True)


def pivot_sources(long_df: pd.DataFrame, *, require_labels: bool = True) -> tuple[pd.DataFrame, list[str]]:
    models = list(long_df["model_name"].drop_duplicates())
    meta_cols = [col for col in META_CANDIDATES if col in long_df.columns]
    if "y_true" in meta_cols and "Y" in meta_cols:
        meta_cols.remove("Y")
    key_cols = score_group_cols(long_df) + ["trial_id"]

    base: pd.DataFrame | None = None
    for model_name in models:
        part = long_df.loc[long_df["model_name"] == model_name].copy()
        part = part[meta_cols + ["prob", "logit"]].rename(
            columns={"prob": f"prob__{model_name}", "logit": f"logit_raw__{model_name}"}
        )
        if base is None:
            base = part
        else:
            merge_cols = [col for col in key_cols if col in base.columns and col in part.columns]
            compare_meta = [
                col
                for col in ("y_true", "clinical_group", "user_id", "video_id")
                if col in base.columns and col in part.columns
            ]
            merged = base.merge(part, on=merge_cols, suffixes=("", "_new"), validate="one_to_one")
            for col in compare_meta:
                new_col = f"{col}_new"
                if new_col in merged.columns:
                    left = merged[col]
                    right = merged[new_col]
                    if left.notna().any() and right.notna().any() and not left.equals(right):
                        raise ValueError(f"Metadata mismatch for {col} while merging {model_name}.")
                    if left.isna().all() and right.notna().any():
                        merged[col] = right
                    merged = merged.drop(columns=[new_col])
            base = merged
    if base is None:
        raise ValueError("No model sources found.")
    validate_subject_table(base, require_labels=require_labels)
    return base, models


def add_subject_normalized_scores(wide: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    out = wide.copy()
    groups = score_group_cols(out)
    for model_name in models:
        prob_col = f"prob__{model_name}"
        logit_col = f"logit_raw__{model_name}"
        out[f"rank__{model_name}"] = out.groupby(groups, sort=False)[prob_col].rank(method="average", pct=True)

        prob_mean = out.groupby(groups, sort=False)[prob_col].transform("mean")
        prob_std = out.groupby(groups, sort=False)[prob_col].transform("std").replace(0.0, 1.0).fillna(1.0)
        out[f"z__{model_name}"] = (out[prob_col] - prob_mean) / prob_std

        logit_mean = out.groupby(groups, sort=False)[logit_col].transform("mean")
        logit_std = out.groupby(groups, sort=False)[logit_col].transform("std").replace(0.0, 1.0).fillna(1.0)
        out[f"logit_z__{model_name}"] = (out[logit_col] - logit_mean) / logit_std
        out[f"logit__{model_name}"] = out[logit_col]
    return out


def score_columns(models: list[str], mode: str) -> list[str]:
    if mode == "prob":
        prefix = "prob"
    elif mode == "rank":
        prefix = "rank"
    elif mode == "z":
        prefix = "z"
    elif mode == "logit":
        prefix = "logit"
    elif mode == "logit_z":
        prefix = "logit_z"
    else:
        raise ValueError(f"Unknown fusion mode: {mode}")
    return [f"{prefix}__{model_name}" for model_name in models]


def fuse_scores(wide: pd.DataFrame, models: list[str], weights: np.ndarray, mode: str) -> np.ndarray:
    cols = score_columns(models, mode)
    x = wide[cols].to_numpy(dtype=float)
    return x @ np.asarray(weights, dtype=float)


def prediction_output_frame(wide: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    cols = [
        col
        for col in ["fold", "subject_id", "user_id", "trial_id", "video_id", "y_true", "clinical_group"]
        if col in wide.columns
    ]
    out = wide[cols].copy()
    if "y_true" in out.columns and "Y" not in out.columns:
        out["Y"] = out["y_true"].astype(int)
    out["prob_pos"] = scores
    return out


def standard_oof_long(wide: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    meta_cols = [
        col
        for col in ["fold", "subject_id", "user_id", "trial_id", "video_id", "y_true", "clinical_group"]
        if col in wide.columns
    ]
    for model_name in models:
        part = wide[meta_cols].copy()
        part["model_name"] = model_name
        part["prob"] = wide[f"prob__{model_name}"].to_numpy(dtype=float)
        part["logit"] = wide[f"logit_raw__{model_name}"].to_numpy(dtype=float)
        rows.append(part)
    return pd.concat(rows, ignore_index=True)
