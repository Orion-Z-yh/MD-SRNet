from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import tensorflow as tf


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TEST_MAT = PROJECT_DIR / "data" / "processed" / "test_eegnet_10s.mat"
DEFAULT_TEST_INFO = PROJECT_DIR / "data" / "processed" / "test_info_10s.csv"
DEFAULT_MODEL_ROOT = PROJECT_DIR / "outputs" / "eegnet_10s_tf_gpu_baseline"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "outputs" / "test_predictions"
EPS = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict test probabilities with saved EEGNet fold models.")
    parser.add_argument("--test-mat", type=Path, default=DEFAULT_TEST_MAT)
    parser.add_argument("--test-info", type=Path, default=DEFAULT_TEST_INFO)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--model-glob", default="fold*/best_finetuned_eegnet.keras")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tag", default="eegnet_10s_fold_mean")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chans", type=int, default=30)
    parser.add_argument("--samples", type=int, default=2500)
    return parser.parse_args()


def load_x_from_mat(mat_file: Path, n_rows: int, chans: int, samples: int) -> np.ndarray:
    with h5py.File(mat_file, "r") as f:
        dataset = f["X"]
        shape = tuple(dataset.shape)
        dims = list(shape)
        sample_axis = dims.index(n_rows)
        chan_axis = dims.index(chans)
        time_axis = dims.index(samples)
        singleton = [idx for idx, dim in enumerate(dims) if dim == 1]
        if len(singleton) != 1:
            raise ValueError(f"Cannot identify singleton axis from X shape {shape}.")
        raw = np.asarray(dataset, dtype=np.float32)
    x = np.transpose(raw, [sample_axis, chan_axis, time_axis, singleton[0]])
    return x.astype(np.float32, copy=False)


def aggregate(info: pd.DataFrame, prob: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    window = info.copy()
    window["prob_pos"] = prob
    group_cols = ["subject_id", "trial_id"]
    agg = {"prob_pos": ("prob_pos", "mean")}
    for col in ["user_id", "video_id", "source_file", "source_parent", "source_format"]:
        if col in window.columns:
            agg[col] = (col, "first")
    if "window_id" in window.columns:
        agg["n_windows"] = ("window_id", "count")
    trial = window.groupby(group_cols, as_index=False, sort=False).agg(**agg)
    trial["pred_top4"] = 0
    for _, part in trial.groupby("subject_id", sort=False):
        top_idx = part.sort_values(["prob_pos", "trial_id"], ascending=[False, True]).head(4).index
        trial.loc[top_idx, "pred_top4"] = 1
    clipped = np.clip(trial["prob_pos"].to_numpy(dtype=float), EPS, 1.0 - EPS)
    trial["logit"] = np.log(clipped / (1.0 - clipped))
    return window, trial


def main() -> None:
    args = parse_args()
    info = pd.read_csv(args.test_info)
    x = load_x_from_mat(args.test_mat, len(info), args.chans, args.samples)
    model_paths = sorted(args.model_root.glob(args.model_glob))
    if not model_paths:
        raise FileNotFoundError(f"No Keras models matched {args.model_root / args.model_glob}")
    probs = []
    for model_path in model_paths:
        model = tf.keras.models.load_model(model_path)
        prob = model.predict(x, batch_size=args.batch_size, verbose=0)[:, 1]
        probs.append(prob)
        print(f"predicted {model_path}")
    prob_mean = np.mean(np.vstack(probs), axis=0)
    out_dir = args.output_root / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    window_pred, trial_pred = aggregate(info, prob_mean)
    for idx, model_path in enumerate(model_paths, start=1):
        window_pred[f"prob_fold{idx}"] = probs[idx - 1]
    window_pred["model_name"] = args.tag
    trial_pred["model_name"] = args.tag
    window_pred.to_csv(out_dir / "test_window_predictions.csv", index=False, encoding="utf-8-sig")
    trial_pred.to_csv(out_dir / "test_trial_predictions.csv", index=False, encoding="utf-8-sig")
    (out_dir / "config.json").write_text(
        json.dumps({**vars(args), "model_paths": [str(p) for p in model_paths]}, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(out_dir / "test_trial_predictions.csv")


if __name__ == "__main__":
    main()
