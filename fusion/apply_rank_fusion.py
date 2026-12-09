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

from fusion.rank_fusion import add_subject_normalized_scores, fuse_scores, load_sources, pivot_sources, prediction_output_frame
from fusion.top4_metrics import apply_topk_per_subject, score_trials, subject_topk_detail, y_column


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply saved rank/z-score fusion weights to OOF or test predictions.")
    parser.add_argument("--prediction", action="append", required=True, help="Prediction source as name=path or path.")
    parser.add_argument("--weights-file", type=Path, required=True, help="best_weights.json from fusion/search_weights.py.")
    parser.add_argument("--out-file", type=Path, required=True, help="Output fused probability CSV.")
    parser.add_argument("--submission-out", type=Path, default=None, help="Optional top-4 submission CSV/XLSX.")
    return parser.parse_args()


def load_weights(path: Path) -> tuple[str, list[str], np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    mode = data["mode"]
    models = list(data["models"])
    weights = np.asarray([float(data["weights"][model]) for model in models], dtype=float)
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(f"Weights must sum to 1, got {weights.sum():.6f}.")
    return mode, models, weights


def write_submission(pred: pd.DataFrame, out_file: Path) -> None:
    subject_col = "user_id" if "user_id" in pred.columns else "subject_id"
    out = pred[[subject_col, "trial_id", "prob_pos"]].copy()
    out = apply_topk_per_subject(out.rename(columns={subject_col: "subject_id"}), "prob_pos")
    out = out.rename(columns={"subject_id": subject_col, "pred_top4": "Emotion_label"})
    out = out[[subject_col, "trial_id", "Emotion_label"]].rename(columns={subject_col: "user_id"})
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.suffix.lower() == ".xlsx":
        out.to_excel(out_file, index=False)
    else:
        out.to_csv(out_file, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    mode, models, weights = load_weights(args.weights_file)
    long_df = load_sources(args.prediction)
    wide, found_models = pivot_sources(long_df, require_labels=False)
    if found_models != models:
        raise ValueError(f"Prediction models {found_models} do not match weights models {models}.")
    wide = add_subject_normalized_scores(wide, models)
    pred = prediction_output_frame(wide, fuse_scores(wide, models, weights, mode))
    pred = apply_topk_per_subject(pred, "prob_pos")
    pred["pred_05"] = (pred["prob_pos"] >= 0.5).astype(int)
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.out_file, index=False, encoding="utf-8-sig")

    y_col = y_column(pred)
    if y_col is not None:
        metrics = score_trials(pred, "prob_pos", y_col)
        detail_file = args.out_file.with_name(args.out_file.stem + "_subject_top4_detail.csv")
        subject_topk_detail(pred, "prob_pos", y_col).to_csv(detail_file, index=False, encoding="utf-8-sig")
        print(metrics)

    if args.submission_out is not None:
        write_submission(pred, args.submission_out)
        print(args.submission_out)
    print(args.out_file)


if __name__ == "__main__":
    main()

