from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TEST_ROOT = PROJECT_DIR / "data" / "test"
DEFAULT_OUT_MAT = PROJECT_DIR / "data" / "processed" / "test_eegnet_10s.mat"
DEFAULT_OUT_INFO = PROJECT_DIR / "data" / "processed" / "test_info_10s.csv"
FS = 250
N_CHANS = 30
N_TRIALS = 8
N_SAMPLES = 2500


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build 10s test EEGNet MAT/info from official-test-like MAT files.")
    parser.add_argument("--test-root", type=Path, default=DEFAULT_TEST_ROOT)
    parser.add_argument("--out-mat", type=Path, default=DEFAULT_OUT_MAT)
    parser.add_argument("--out-info", type=Path, default=DEFAULT_OUT_INFO)
    parser.add_argument("--fs", type=int, default=FS)
    parser.add_argument("--n-chans", type=int, default=N_CHANS)
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    parser.add_argument("--samples", type=int, default=N_SAMPLES)
    parser.add_argument(
        "--allow-train-like-labeled",
        action="store_true",
        help="Allow EEG_data_neu/EEG_data_pos files by taking the first 10s of each 50s trial. Not for official submissions.",
    )
    return parser.parse_args()


def as_channels_time(array: np.ndarray, n_chans: int) -> np.ndarray:
    x = np.asarray(array, dtype=np.float32)
    x = np.squeeze(x)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D EEG array, got shape {x.shape}.")
    if x.shape[0] == n_chans:
        return x
    if x.shape[1] == n_chans:
        return x.T
    raise ValueError(f"Cannot identify channel axis for shape {x.shape}.")


def split_continuous_8x10s(x: np.ndarray, n_trials: int, samples: int) -> list[np.ndarray]:
    expected = n_trials * samples
    if x.shape[1] != expected:
        raise ValueError(f"Expected {expected} time samples, got {x.shape[1]}.")
    return [x[:, i * samples : (i + 1) * samples] for i in range(n_trials)]


def split_train_like_50s(x: np.ndarray, samples: int) -> list[np.ndarray]:
    if x.shape[1] % (5 * samples) != 0:
        raise ValueError(f"Train-like array length {x.shape[1]} is not divisible by 5*{samples}.")
    n_trials = x.shape[1] // (5 * samples)
    return [x[:, i * 5 * samples : i * 5 * samples + samples] for i in range(n_trials)]


def read_subject_trials(path: Path, args: argparse.Namespace) -> tuple[list[np.ndarray], str]:
    try:
        handle = h5py.File(path, "r")
    except OSError:
        mat = {key: value for key, value in sio.loadmat(path).items() if not key.startswith("__")}
        if {"EEG_data_neu", "EEG_data_pos"}.issubset(mat):
            if not args.allow_train_like_labeled:
                raise ValueError(
                    f"{path} contains EEG_data_neu/EEG_data_pos and looks like labeled training data. "
                    "Pass --allow-train-like-labeled only for diagnostics, not official submission generation."
                )
            neu = split_train_like_50s(as_channels_time(mat["EEG_data_neu"], args.n_chans), args.samples)
            pos = split_train_like_50s(as_channels_time(mat["EEG_data_pos"], args.n_chans), args.samples)
            trials = neu + pos
            if len(trials) != args.n_trials:
                raise ValueError(f"{path} produced {len(trials)} train-like trials; expected {args.n_trials}.")
            return trials, "train_like_labeled_first10s"
        candidates = []
        for key, value in mat.items():
            arr = np.asarray(value)
            if arr.ndim == 2 and args.n_chans in arr.shape and args.n_trials * args.samples in arr.shape:
                candidates.append(key)
        if not candidates:
            raise ValueError(f"No official-like continuous EEG dataset found in {path}; variables={list(mat)}.")
        x = as_channels_time(mat[candidates[0]], args.n_chans)
        return split_continuous_8x10s(x, args.n_trials, args.samples), f"official_like:{candidates[0]}"

    with handle as f:
        keys = list(f.keys())
        if {"EEG_data_neu", "EEG_data_pos"}.issubset(keys):
            if not args.allow_train_like_labeled:
                raise ValueError(
                    f"{path} contains EEG_data_neu/EEG_data_pos and looks like labeled training data. "
                    "Pass --allow-train-like-labeled only for diagnostics, not official submission generation."
                )
            neu = split_train_like_50s(as_channels_time(f["EEG_data_neu"][()], args.n_chans), args.samples)
            pos = split_train_like_50s(as_channels_time(f["EEG_data_pos"][()], args.n_chans), args.samples)
            trials = neu + pos
            if len(trials) != args.n_trials:
                raise ValueError(f"{path} produced {len(trials)} train-like trials; expected {args.n_trials}.")
            return trials, "train_like_labeled_first10s"

        candidates = []
        for key in keys:
            obj = f[key]
            if not hasattr(obj, "shape"):
                continue
            shape = tuple(obj.shape)
            if len(shape) == 2 and args.n_chans in shape and args.n_trials * args.samples in shape:
                candidates.append(key)
        if not candidates:
            raise ValueError(f"No official-like continuous EEG dataset found in {path}; keys={keys}.")
        x = as_channels_time(f[candidates[0]][()], args.n_chans)
        return split_continuous_8x10s(x, args.n_trials, args.samples), f"official_like:{candidates[0]}"


def main() -> None:
    args = parse_args()
    mat_files = sorted(args.test_root.rglob("*.mat"))
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found under {args.test_root}.")

    x_rows = []
    info_rows = []
    for path in mat_files:
        trials, source_format = read_subject_trials(path, args)
        subject_id = path.stem
        for trial_idx, trial in enumerate(trials, start=1):
            if trial.shape != (args.n_chans, args.samples):
                raise ValueError(f"{path} trial {trial_idx} shape {trial.shape}, expected {(args.n_chans, args.samples)}.")
            x_rows.append(trial.T.astype(np.float32))  # time, channels for HDF5 layout below
            info_rows.append(
                {
                    "subject_id": subject_id,
                    "user_id": subject_id,
                    "trial_id": trial_idx,
                    "video_id": trial_idx,
                    "window_id": 1,
                    "source_file": str(path),
                    "source_parent": path.parent.name,
                    "source_format": source_format,
                }
            )
        print(f"processed subject={subject_id} trials={len(trials)} format={source_format}")

    x = np.stack(x_rows, axis=0)  # rows, time, channels
    x = x[:, None, :, :]  # rows, singleton, time, channels; compatible with existing loaders
    info = pd.DataFrame(info_rows)
    counts = info.groupby("subject_id")["trial_id"].nunique()
    if not (counts == args.n_trials).all():
        raise ValueError(f"Every subject must have {args.n_trials} trials. Bad: {counts[counts != args.n_trials].to_dict()}")

    args.out_mat.parent.mkdir(parents=True, exist_ok=True)
    args.out_info.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.out_mat, "w") as f:
        f.create_dataset("X", data=x.astype(np.float32), compression="gzip")
        f.create_dataset("fs", data=np.array([[args.fs]], dtype="float64"))
        f.create_dataset("nChans", data=np.array([[args.n_chans]], dtype="float64"))
        f.create_dataset("windowSamples", data=np.array([[args.samples]], dtype="float64"))
        f.create_dataset("windowSec", data=np.array([[args.samples / args.fs]], dtype="float64"))
        f.attrs["created_by"] = "scripts/build_test_eegnet_10s.py"
        f.attrs["test_root"] = str(args.test_root)
    info.to_csv(args.out_info, index=False, encoding="utf-8-sig")
    args.out_mat.with_suffix(args.out_mat.suffix + ".json").write_text(
        json.dumps({**vars(args), "n_rows": int(len(info)), "n_subjects": int(info["subject_id"].nunique())}, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(args.out_mat)
    print(args.out_info)


if __name__ == "__main__":
    main()
