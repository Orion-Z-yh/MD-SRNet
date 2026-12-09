from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.covariance import LedoitWolf, OAS

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from preprocess.euclidean_alignment import align_subject
from preprocess.subject_norm import identify_axes, to_sample_channel_time


DEFAULT_MAT_FILE = PROJECT_DIR / "data" / "processed" / "train_eegnet_10s_folds.mat"
DEFAULT_INFO_CSV = PROJECT_DIR / "data" / "processed" / "train_info_folds.csv"
DEFAULT_CACHE = PROJECT_DIR / "outputs" / "riemann_filterbank_covariances.npz"
FS = 250
EPS = 1e-6
BANDS = [
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 14.0),
    ("beta", 14.0, 31.0),
    ("low_gamma", 31.0, 45.0),
    ("high_gamma", 45.0, 70.0),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract filter-bank covariance tensors for Riemann branch.")
    parser.add_argument("--mat-file", type=Path, default=DEFAULT_MAT_FILE)
    parser.add_argument("--info-csv", type=Path, default=DEFAULT_INFO_CSV)
    parser.add_argument("--out-file", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--dataset", default="X")
    parser.add_argument("--fs", type=int, default=FS)
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--shrinkage", choices=["ledoit_wolf", "oas", "fixed"], default="oas")
    parser.add_argument("--fixed-shrinkage", type=float, default=0.10)
    parser.add_argument("--alignment", choices=["none", "ea"], default="none")
    parser.add_argument("--ea-shrinkage", type=float, default=0.05)
    return parser.parse_args()


def bandpass(x: np.ndarray, fs: int, low: float, high: float, order: int) -> np.ndarray:
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32, copy=False)


def shrink_cov(x: np.ndarray, method: str, fixed_shrinkage: float) -> np.ndarray:
    # x: channels, time
    xt = (x - x.mean(axis=-1, keepdims=True)).T
    if method == "ledoit_wolf":
        cov = LedoitWolf().fit(xt).covariance_
    elif method == "oas":
        cov = OAS().fit(xt).covariance_
    else:
        empirical = np.cov(xt, rowvar=False)
        trace = np.trace(empirical) / empirical.shape[0]
        cov = (1.0 - fixed_shrinkage) * empirical + fixed_shrinkage * trace * np.eye(empirical.shape[0])
    cov = (cov + cov.T) / 2.0
    cov = cov / max(float(np.trace(cov)), EPS)
    return cov.astype(np.float32)


def extract_subject_covariances(
    x_subject: np.ndarray,
    *,
    fs: int,
    filter_order: int,
    shrinkage: str,
    fixed_shrinkage: float,
) -> np.ndarray:
    # x_subject: rows, channels, time
    rows = []
    for _, low, high in BANDS:
        x_band = bandpass(x_subject, fs, low, high, filter_order)
        band_covs = [shrink_cov(x_band[i], shrinkage, fixed_shrinkage) for i in range(x_band.shape[0])]
        rows.append(np.stack(band_covs, axis=0))
    return np.stack(rows, axis=1).astype(np.float32)  # rows, bands, channels, channels


def extract_covariance_cache(
    mat_file: Path,
    info_csv: Path,
    out_file: Path,
    *,
    dataset: str = "X",
    fs: int = FS,
    filter_order: int = 4,
    shrinkage: str = "oas",
    fixed_shrinkage: float = 0.10,
    alignment: str = "none",
    ea_shrinkage: float = 0.05,
) -> None:
    info = pd.read_csv(info_csv)
    cov_parts = []
    row_parts = []
    with h5py.File(mat_file, "r") as f:
        x_src = f[dataset]
        axes = identify_axes(tuple(x_src.shape), len(info))
        for subject_id, part in info.groupby("subject_id", sort=False):
            indices = part.index.to_numpy(dtype=np.int64)
            x = to_sample_channel_time(np.asarray(x_src[indices], dtype=np.float32), axes)
            if alignment == "ea":
                x = align_subject(x, ea_shrinkage)
            cov = extract_subject_covariances(
                x,
                fs=fs,
                filter_order=filter_order,
                shrinkage=shrinkage,
                fixed_shrinkage=fixed_shrinkage,
            )
            cov_parts.append(cov)
            row_parts.append(indices)
            print(f"covariances subject={subject_id} rows={len(indices)}")

    order = np.concatenate(row_parts)
    covariances = np.concatenate(cov_parts, axis=0)
    inverse_order = np.argsort(order)
    covariances = covariances[inverse_order]

    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        covariances=covariances,
        band_names=np.asarray([band for band, _, _ in BANDS]),
        source_mat_file=str(mat_file),
        info_csv=str(info_csv),
        fs=fs,
        shrinkage=shrinkage,
        alignment=alignment,
    )
    out_file.with_suffix(out_file.suffix + ".json").write_text(
        json.dumps(
            {
                "mat_file": str(mat_file),
                "info_csv": str(info_csv),
                "out_file": str(out_file),
                "dataset": dataset,
                "fs": fs,
                "filter_order": filter_order,
                "shrinkage": shrinkage,
                "fixed_shrinkage": fixed_shrinkage,
                "alignment": alignment,
                "ea_shrinkage": ea_shrinkage,
                "bands": BANDS,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    extract_covariance_cache(
        args.mat_file,
        args.info_csv,
        args.out_file,
        dataset=args.dataset,
        fs=args.fs,
        filter_order=args.filter_order,
        shrinkage=args.shrinkage,
        fixed_shrinkage=args.fixed_shrinkage,
        alignment=args.alignment,
        ea_shrinkage=args.ea_shrinkage,
    )
    print(args.out_file)


if __name__ == "__main__":
    main()
