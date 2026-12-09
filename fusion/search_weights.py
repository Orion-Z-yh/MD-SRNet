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
    fuse_scores,
    load_sources,
    pivot_sources,
    prediction_output_frame,
    standard_oof_long,
)
from fusion.top4_metrics import (
    apply_topk_per_subject,
    clinical_group_scores,
    fold_scores,
    score_trials,
    subject_topk_detail,
)


DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "outputs" / "rank_fusion"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search non-negative subject-wise rank/z-score fusion weights.")
    parser.add_argument(
        "--prediction",
        action="append",
        required=True,
        help="Prediction source as name=path or path. File must contain subject_id, trial_id, and prob_pos/prob.",
    )
    parser.add_argument("--mode", choices=["prob", "rank", "z", "logit", "logit_z"], default="rank")
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--tag", default="rank_fusion")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--nested", action="store_true", help="Select weights on non-held-out folds per fold.")
    parser.add_argument("--max-candidates", type=int, default=500000)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def integer_compositions(total: int, parts: int):
    if parts == 1:
        yield (total,)
        return
    for value in range(total + 1):
        for tail in integer_compositions(total - value, parts - 1):
            yield (value, *tail)


def candidate_weights(n_models: int, step: float, max_candidates: int) -> np.ndarray:
    if step <= 0 or step > 1:
        raise ValueError("--step must be in (0, 1].")
    total = int(round(1.0 / step))
    if not np.isclose(total * step, 1.0):
        raise ValueError("--step must evenly divide 1.0, e.g. 0.1, 0.05, 0.025.")
    rows = []
    for comp in integer_compositions(total, n_models):
        rows.append(np.asarray(comp, dtype=float) / total)
        if len(rows) > max_candidates:
            raise ValueError(
                f"Weight grid exceeded --max-candidates={max_candidates}; increase --step or reduce sources."
            )
    return np.vstack(rows)


def scan_weights(wide: pd.DataFrame, models: list[str], weights: np.ndarray, mode: str) -> pd.DataFrame:
    rows = []
    y_col = "y_true"
    for weight in weights:
        scores = fuse_scores(wide, models, weight, mode)
        pred = prediction_output_frame(wide, scores)
        metric = score_trials(pred, "prob_pos", y_col)
        row = {f"weight_{model}": float(value) for model, value in zip(models, weight, strict=False)}
        row.update(metric)
        rows.append(row)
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


def main() -> None:
    args = parse_args()
    long_df = load_sources(args.prediction)
    wide, models = pivot_sources(long_df, require_labels=True)
    wide = add_subject_normalized_scores(wide, models)
    weights = candidate_weights(len(models), args.step, args.max_candidates)

    out_dir = args.output_root / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    standard_oof_long(wide, models).to_csv(out_dir / "standard_oof_predictions.csv", index=False, encoding="utf-8-sig")
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": args.mode,
                "step": args.step,
                "models": models,
                "predictions": args.prediction,
                "nested": args.nested,
                "random_state": args.random_state,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    scan = scan_weights(wide, models, weights, args.mode)
    scan.to_csv(out_dir / "weight_scan.csv", index=False, encoding="utf-8-sig")
    best_weight = weights_from_row(scan.iloc[0], models)
    (out_dir / "best_weights.json").write_text(
        json.dumps(
            {
                "mode": args.mode,
                "models": models,
                "weights": {model: float(weight) for model, weight in zip(models, best_weight, strict=False)},
                "source": "global_weight_scan_first_row",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    best_pred = prediction_output_frame(wide, fuse_scores(wide, models, best_weight, args.mode))
    save_prediction_bundle(out_dir / "best", best_pred)

    if args.nested:
        if "fold" not in wide.columns:
            raise ValueError("--nested requires a fold column in all prediction sources.")
        nested_parts = []
        selection_rows = []
        for fold in sorted(wide["fold"].unique()):
            train_wide = wide.loc[wide["fold"] != fold].copy()
            heldout_wide = wide.loc[wide["fold"] == fold].copy()
            fold_scan = scan_weights(train_wide, models, weights, args.mode)
            fold_weight = weights_from_row(fold_scan.iloc[0], models)
            fold_pred = prediction_output_frame(
                heldout_wide,
                fuse_scores(heldout_wide, models, fold_weight, args.mode),
            )
            nested_parts.append(fold_pred)
            heldout_metric = score_trials(fold_pred, "prob_pos", "y_true")
            row = {"heldout_fold": int(fold), **{f"weight_{m}": w for m, w in zip(models, fold_weight, strict=False)}}
            row.update({f"train_{k}": v for k, v in fold_scan.iloc[0].items() if not str(k).startswith("weight_")})
            row.update({f"heldout_{k}": v for k, v in heldout_metric.items()})
            selection_rows.append(row)
        nested_pred = pd.concat(nested_parts, ignore_index=True).sort_values(["fold", "subject_id", "trial_id"])
        save_prediction_bundle(out_dir / "nested", nested_pred)
        pd.DataFrame(selection_rows).to_csv(out_dir / "nested_weight_selection.csv", index=False, encoding="utf-8-sig")

    print("===== Rank fusion search =====")
    print(f"Output: {out_dir}")
    print(f"Mode: {args.mode}")
    print(f"Models: {models}")
    print("Best weights:")
    print(scan.head(1).to_string(index=False))


if __name__ == "__main__":
    main()
