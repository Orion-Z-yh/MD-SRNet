from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from preprocess.subject_norm import (
    copy_non_x_datasets,
    from_sample_channel_time,
    identify_axes,
    to_sample_channel_time,
)


DEFAULT_MAT_FILE = PROJECT_DIR / "data" / "processed" / "train_eegnet_10s_folds.mat"
DEFAULT_INFO_CSV = PROJECT_DIR / "data" / "processed" / "train_info_folds.csv"
DEFAULT_OUT_FILE = PROJECT_DIR / "data" / "processed" / "train_eegnet_10s_ea.mat"
EPS = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a Euclidean-aligned EEG MAT file per subject.")
    parser.add_argument("--mat-file", type=Path, default=DEFAULT_MAT_FILE)
    parser.add_argument("--info-csv", type=Path, default=DEFAULT_INFO_CSV)
    parser.add_argument("--out-file", type=Path, default=DEFAULT_OUT_FILE)
    parser.add_argument("--dataset", default="X")
    parser.add_argument("--shrinkage", type=float, default=0.05)
    return parser.parse_args()


def average_covariance(x: np.ndarray, shrinkage: float) -> np.ndarray:
    # x: rows, channels, time
    centered = x - x.mean(axis=-1, keepdims=True)
    cov = np.matmul(centered, np.swapaxes(centered, 1, 2)) / max(x.shape[-1] - 1, 1)
    cov_mean = cov.mean(axis=0)
    trace = np.trace(cov_mean) / cov_mean.shape[0]
    cov_mean = (1.0 - shrinkage) * cov_mean + shrinkage * trace * np.eye(cov_mean.shape[0], dtype=np.float32)
    cov_mean = (cov_mean + cov_mean.T) / 2.0
    return cov_mean.astype(np.float32)


def inv_sqrtm(matrix: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(matrix)
    vals = np.clip(vals, EPS, None)
    return (vecs * (1.0 / np.sqrt(vals))[None, :]) @ vecs.T


def align_subject(x: np.ndarray, shrinkage: float) -> np.ndarray:
    whitening = inv_sqrtm(average_covariance(x, shrinkage)).astype(np.float32)
    aligned = np.einsum("ij,bjt->bit", whitening, x)
    return np.nan_to_num(aligned, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def align_mat(mat_file: Path, info_csv: Path, out_file: Path, dataset: str, shrinkage: float) -> None:
    if not (0.0 <= shrinkage < 1.0):
        raise ValueError("--shrinkage must be in [0, 1).")
    info = pd.read_csv(info_csv)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(mat_file, "r") as src, h5py.File(out_file, "w") as dst:
        x_src = src[dataset]
        axes = identify_axes(tuple(x_src.shape), len(info))
        x_dst = dst.create_dataset(dataset, shape=x_src.shape, dtype="float32", chunks=x_src.chunks)
        copy_non_x_datasets(src, dst, dataset)
        for subject_id, part in info.groupby("subject_id", sort=False):
            indices = part.index.to_numpy(dtype=np.int64)
            raw = np.asarray(x_src[indices], dtype=np.float32)
            x = to_sample_channel_time(raw, axes)
            x_aligned = align_subject(x, shrinkage)
            x_dst[indices] = from_sample_channel_time(x_aligned, axes)
            print(f"aligned subject={subject_id} rows={len(indices)}")
        dst.attrs["created_by"] = "preprocess/euclidean_alignment.py"
        dst.attrs["source_mat_file"] = str(mat_file)
        dst.attrs["info_csv"] = str(info_csv)
        dst.attrs["shrinkage"] = shrinkage

    out_file.with_suffix(out_file.suffix + ".json").write_text(
        json.dumps(
            {
                "source": str(mat_file),
                "info_csv": str(info_csv),
                "out_file": str(out_file),
                "dataset": dataset,
                "shrinkage": shrinkage,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    align_mat(args.mat_file, args.info_csv, args.out_file, args.dataset, args.shrinkage)
    print(args.out_file)


if __name__ == "__main__":
    main()
