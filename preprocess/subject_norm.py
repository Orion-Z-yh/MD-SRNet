from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MAT_FILE = PROJECT_DIR / "data" / "processed" / "train_eegnet_10s_folds.mat"
DEFAULT_INFO_CSV = PROJECT_DIR / "data" / "processed" / "train_info_folds.csv"
DEFAULT_OUT_FILE = PROJECT_DIR / "data" / "processed" / "train_eegnet_10s_subject_norm.mat"
EPS = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a subject-wise channel-normalized EEG MAT file.")
    parser.add_argument("--mat-file", type=Path, default=DEFAULT_MAT_FILE)
    parser.add_argument("--info-csv", type=Path, default=DEFAULT_INFO_CSV)
    parser.add_argument("--out-file", type=Path, default=DEFAULT_OUT_FILE)
    parser.add_argument("--method", choices=["standard", "robust"], default="standard")
    parser.add_argument("--dataset", default="X")
    return parser.parse_args()


def identify_axes(shape: tuple[int, ...], n_rows: int) -> tuple[int, int, int, int]:
    dims = list(shape)
    sample_axis = dims.index(n_rows)
    singleton = [idx for idx, dim in enumerate(dims) if dim == 1]
    if len(singleton) != 1:
        raise ValueError(f"Expected one singleton feature axis in X shape {shape}.")
    feature_axis = singleton[0]
    remaining = [idx for idx in range(len(dims)) if idx not in {sample_axis, feature_axis}]
    chan_axis = min(remaining, key=lambda idx: dims[idx])
    time_axis = max(remaining, key=lambda idx: dims[idx])
    return sample_axis, chan_axis, time_axis, feature_axis


def to_sample_channel_time(raw: np.ndarray, axes: tuple[int, int, int, int]) -> np.ndarray:
    sample_axis, chan_axis, time_axis, feature_axis = axes
    x = np.transpose(raw, [sample_axis, chan_axis, time_axis, feature_axis])
    return np.squeeze(x, axis=-1)


def from_sample_channel_time(x: np.ndarray, axes: tuple[int, int, int, int]) -> np.ndarray:
    expanded = x[..., None]
    inverse = np.argsort(np.asarray(axes))
    return np.transpose(expanded, inverse)


def subject_stats(x: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    # x: rows, channels, time
    if method == "standard":
        center = x.mean(axis=(0, 2), keepdims=True)
        scale = x.std(axis=(0, 2), keepdims=True)
    else:
        center = np.median(x, axis=(0, 2), keepdims=True)
        mad = np.median(np.abs(x - center), axis=(0, 2), keepdims=True)
        scale = 1.4826 * mad
    return center.astype(np.float32), np.clip(scale.astype(np.float32), EPS, None)


def copy_non_x_datasets(src: h5py.File, dst: h5py.File, x_name: str) -> None:
    for key in src.keys():
        if key == x_name:
            continue
        src.copy(key, dst, name=key)


def normalize_mat(mat_file: Path, info_csv: Path, out_file: Path, method: str, dataset: str = "X") -> None:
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
            center, scale = subject_stats(x, method)
            x_norm = np.nan_to_num((x - center) / scale, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            x_dst[indices] = from_sample_channel_time(x_norm, axes)
            print(f"normalized subject={subject_id} rows={len(indices)}")

        dst.attrs["created_by"] = "preprocess/subject_norm.py"
        dst.attrs["normalization_method"] = method
        dst.attrs["source_mat_file"] = str(mat_file)
        dst.attrs["info_csv"] = str(info_csv)

    sidecar = out_file.with_suffix(out_file.suffix + ".json")
    sidecar.write_text(
        json.dumps(
            {
                "source": str(mat_file),
                "info_csv": str(info_csv),
                "out_file": str(out_file),
                "method": method,
                "dataset": dataset,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    normalize_mat(args.mat_file, args.info_csv, args.out_file, args.method, args.dataset)
    print(args.out_file)


if __name__ == "__main__":
    main()

