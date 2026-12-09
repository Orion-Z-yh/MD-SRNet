from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from fusion.rank_fusion import (
    add_subject_normalized_scores,
    load_sources,
    pivot_sources,
    prediction_output_frame,
    score_columns,
    standard_oof_long,
)
from fusion.search_weights import candidate_weights
from fusion.top4_metrics import (
    apply_topk_per_subject,
    clinical_group_scores,
    fold_scores,
    score_group_cols,
    score_trials,
    subject_topk_detail,
)


DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "outputs" / "rank_fusion_fast"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast rank/prob/z fusion scan with optional nested held-out selection.")
    parser.add_argument(
        "--prediction",
        action="append",
        required=True,
        help="Prediction source as name=path or path. File must contain subject_id, trial_id, and prob_pos/prob.",
    )
    parser.add_argument("--mode", choices=["prob", "rank", "z", "logit", "logit_z"], default="rank")
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--tag", default="rank_fusion_fast")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--nested", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=500000)
    parser.add_argument("--auc-chunk-size", type=int, default=256)
    return parser.parse_args()


def _group_slices(df: pd.DataFrame) -> list[np.ndarray]:
    groups = score_group_cols(df)
    return [idx.to_numpy(dtype=int) for _, idx in df.groupby(groups, sort=False).groups.items()]


def _top4_true_selected(scores: np.ndarray, y: np.ndarray, group_indices: list[np.ndarray]) -> np.ndarray:
    selected_true = np.zeros(scores.shape[1], dtype=float)
    for idx in group_indices:
        block_scores = scores[idx, :]
        block_y = y[idx]
        top = np.argpartition(-block_scores, kth=3, axis=0)[:4, :]
        selected_true += block_y[top].sum(axis=0)
    return selected_true


def _subject_pairwise_auc(scores: np.ndarray, y: np.ndarray, group_indices: list[np.ndarray]) -> np.ndarray:
    acc = np.zeros(scores.shape[1], dtype=float)
    n_blocks = 0
    for idx in group_indices:
        block_y = y[idx]
        pos = scores[idx[block_y == 1], :]
        neg = scores[idx[block_y == 0], :]
        if pos.size == 0 or neg.size == 0:
            continue
        diff = pos[:, None, :] - neg[None, :, :]
        acc += ((diff > 0).sum(axis=(0, 1)) + 0.5 * (diff == 0).sum(axis=(0, 1))) / diff.shape[0] / diff.shape[1]
        n_blocks += 1
    if n_blocks == 0:
        return np.full(scores.shape[1], np.nan)
    return acc / n_blocks


def _global_auc(scores: np.ndarray, y: np.ndarray, chunk_size: int) -> np.ndarray:
    pos = scores[y == 1, :]
    neg = scores[y == 0, :]
    if pos.size == 0 or neg.size == 0:
        return np.full(scores.shape[1], np.nan)
    out = np.empty(scores.shape[1], dtype=float)
    denom = float(pos.shape[0] * neg.shape[0])
    for start in range(0, scores.shape[1], chunk_size):
        end = min(start + chunk_size, scores.shape[1])
        diff = pos[:, None, start:end] - neg[None, :, start:end]
        out[start:end] = ((diff > 0).sum(axis=(0, 1)) + 0.5 * (diff == 0).sum(axis=(0, 1))) / denom
    return out


def fast_scan(
    wide: pd.DataFrame,
    models: list[str],
    weights: np.ndarray,
    mode: str,
    *,
    auc_chunk_size: int,
) -> pd.DataFrame:
    wide = wide.reset_index(drop=True)
    x = wide[score_columns(models, mode)].to_numpy(dtype=float)
    scores = x @ weights.T
    y = wide["y_true"].to_numpy(dtype=int)
    group_indices = _group_slices(wide)

    selected_true = _top4_true_selected(scores, y, group_indices)
    positives = max(float(y.sum()), 1.0)
    acc_top4 = selected_true / positives
    pred05 = scores >= 0.5
    acc05 = (pred05 == y[:, None]).mean(axis=0)
    pos_rate = y.mean()
    tp = ((pred05 == 1) & (y[:, None] == 1)).sum(axis=0)
    tn = ((pred05 == 0) & (y[:, None] == 0)).sum(axis=0)
    bacc05 = 0.5 * (tp / max(float(y.sum()), 1.0) + tn / max(float((1 - y).sum()), 1.0))
    subject_auc = _subject_pairwise_auc(scores, y, group_indices)
    auc = _global_auc(scores, y, auc_chunk_size)

    rows = {f"weight_{model}": weights[:, i] for i, model in enumerate(models)}
    rows.update(
        {
            "n_rows": float(len(wide)),
            "n_subject_blocks": float(len(group_indices)),
            "acc_05": acc05,
            "bacc_05": bacc05,
            "acc_top4": acc_top4,
            "bacc_top4": acc_top4 if np.isclose(pos_rate, 0.5) else acc_top4,
            "auc": auc,
            "subject_auc": subject_auc,
            "pairwise_rank_acc": subject_auc,
        }
    )
    return pd.DataFrame(rows).sort_values(
        ["acc_top4", "subject_auc", "pairwise_rank_acc", "auc", "acc_05"],
        ascending=False,
    )


def weights_from_row(row: pd.Series, models: list[str]) -> np.ndarray:
    return np.asarray([float(row[f"weight_{model}"]) for model in models], dtype=float)


def save_prediction_bundle(prefix: Path, pred: pd.DataFrame) -> None:
    pred = apply_topk_per_subject(pred, "prob_pos")
    pred["pred_05"] = (pred["prob_pos"] >= 0.5).astype(int)
    pred.to_csv(prefix.with_name(prefix.name + "_trial_predictions.csv"), index=False, encoding="utf-8-sig")
    fold_scores(pred, "prob_pos", "y_true").to_csv(
        prefix.with_name(prefix.name + "_fold_summary.csv"), index=False, encoding="utf-8-sig"
    )
    clinical_group_scores(pred, "prob_pos", "y_true").to_csv(
        prefix.with_name(prefix.name + "_group_summary.csv"), index=False, encoding="utf-8-sig"
    )
    subject_topk_detail(pred, "prob_pos", "y_true").to_csv(
        prefix.with_name(prefix.name + "_subject_top4_detail.csv"), index=False, encoding="utf-8-sig"
    )


def exact_prediction_frame(wide: pd.DataFrame, models: list[str], weight: np.ndarray, mode: str) -> pd.DataFrame:
    scores = wide[score_columns(models, mode)].to_numpy(dtype=float) @ weight
    return prediction_output_frame(wide, scores)


def main() -> None:
    args = parse_args()
    long_df = load_sources(args.prediction)
    wide, models = pivot_sources(long_df, require_labels=True)
    wide = add_subject_normalized_scores(wide, models)
    weights = candidate_weights(len(models), args.step, args.max_candidates)

    out_dir = args.output_root / args.tag
    out_dir.mkdir(parents=True, exist_ok=False)
    standard_oof_long(wide, models).to_csv(out_dir / "standard_oof_predictions.csv", index=False, encoding="utf-8-sig")
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "mode": args.mode,
                "step": args.step,
                "models": models,
                "predictions": args.prediction,
                "nested": args.nested,
                "auc_chunk_size": args.auc_chunk_size,
                "implementation": "fusion/search_weights_fast.py",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    scan = fast_scan(wide, models, weights, args.mode, auc_chunk_size=args.auc_chunk_size)
    scan.to_csv(out_dir / "weight_scan.csv", index=False, encoding="utf-8-sig")
    best_weight = weights_from_row(scan.iloc[0], models)
    (out_dir / "best_weights.json").write_text(
        json.dumps(
            {
                "mode": args.mode,
                "models": models,
                "weights": {model: float(weight) for model, weight in zip(models, best_weight, strict=False)},
                "source": "global_fast_weight_scan_first_row",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    save_prediction_bundle(out_dir / "best", exact_prediction_frame(wide, models, best_weight, args.mode))

    if args.nested:
        if "fold" not in wide.columns:
            raise ValueError("--nested requires a fold column in all prediction sources.")
        nested_parts = []
        selection_rows = []
        for fold in sorted(wide["fold"].unique()):
            train_wide = wide.loc[wide["fold"] != fold].copy()
            heldout_wide = wide.loc[wide["fold"] == fold].copy()
            fold_scan = fast_scan(train_wide, models, weights, args.mode, auc_chunk_size=args.auc_chunk_size)
            fold_weight = weights_from_row(fold_scan.iloc[0], models)
            fold_pred = exact_prediction_frame(heldout_wide, models, fold_weight, args.mode)
            nested_parts.append(fold_pred)
            heldout_metric = score_trials(fold_pred, "prob_pos", "y_true")
            row = {"heldout_fold": int(fold), **{f"weight_{m}": w for m, w in zip(models, fold_weight, strict=False)}}
            row.update({f"train_{k}": v for k, v in fold_scan.iloc[0].items() if not str(k).startswith("weight_")})
            row.update({f"heldout_{k}": v for k, v in heldout_metric.items()})
            selection_rows.append(row)
        nested_pred = pd.concat(nested_parts, ignore_index=True).sort_values(["fold", "subject_id", "trial_id"])
        save_prediction_bundle(out_dir / "nested", nested_pred)
        pd.DataFrame(selection_rows).to_csv(out_dir / "nested_weight_selection.csv", index=False, encoding="utf-8-sig")

    print("===== Fast fusion search =====")
    print(f"Output: {out_dir}")
    print(f"Mode: {args.mode}")
    print(f"Models: {models}")
    print(scan.head(1).to_string(index=False))


if __name__ == "__main__":
    main()
