from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import skew


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MAT_FILE = PROJECT_DIR / "data" / "processed" / "train_eegnet_10s_folds.mat"
DEFAULT_INFO_CSV = PROJECT_DIR / "data" / "processed" / "train_info_folds.csv"
DEFAULT_OUT_FILE = PROJECT_DIR / "data" / "processed" / "train_direction2_features.npz"
DEFAULT_COLUMNS_FILE = PROJECT_DIR / "data" / "processed" / "train_direction2_feature_columns.csv"

FS = 250
N_CHANS = 30
N_SAMPLES = 2500
EPS = 1e-8

CHANNEL_NAMES = [
    "FP1",
    "FP2",
    "F7",
    "F3",
    "FZ",
    "F4",
    "F8",
    "FT7",
    "FC3",
    "FCZ",
    "FC4",
    "FT8",
    "T3",
    "C3",
    "CZ",
    "C4",
    "T4",
    "TP7",
    "CP3",
    "CPZ",
    "CP4",
    "TP8",
    "T5",
    "P3",
    "PZ",
    "P4",
    "T6",
    "O1",
    "OZ",
    "O2",
]

BANDS = [
    ("delta", 1.0, 4.0, False),
    ("theta", 4.0, 8.0, False),
    ("alpha", 8.0, 14.0, False),
    ("beta", 14.0, 31.0, False),
    ("gamma", 31.0, 45.0, True),
]

SYMMETRIC_PAIRS = [
    ("FP1", "FP2"),
    ("F7", "F8"),
    ("F3", "F4"),
    ("FT7", "FT8"),
    ("FC3", "FC4"),
    ("T3", "T4"),
    ("C3", "C4"),
    ("TP7", "TP8"),
    ("CP3", "CP4"),
    ("T5", "T6"),
    ("P3", "P4"),
    ("O1", "O2"),
]

FRONTAL_ALPHA_PAIRS = [
    ("FP1", "FP2"),
    ("F7", "F8"),
    ("F3", "F4"),
]

BAND_RATIO_PAIRS = [
    ("theta", "alpha"),
    ("alpha", "beta"),
    ("beta", "gamma"),
    ("theta", "beta"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract direction-2 spectral and spatial EEG features from 10s windows."
    )
    parser.add_argument("--mat-file", type=Path, default=DEFAULT_MAT_FILE)
    parser.add_argument("--info-csv", type=Path, default=DEFAULT_INFO_CSV)
    parser.add_argument("--out-file", type=Path, default=DEFAULT_OUT_FILE)
    parser.add_argument("--columns-file", type=Path, default=DEFAULT_COLUMNS_FILE)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--fs", type=int, default=FS)
    parser.add_argument("--window-sec", type=float, default=1.0)
    return parser.parse_args()


def identify_axes(shape: tuple[int, ...], n_rows: int, n_chans: int, n_samples: int) -> tuple[int, int, int, int]:
    dims = list(shape)
    sample_axis = dims.index(n_rows)
    chan_axis = dims.index(n_chans)
    time_axis = dims.index(n_samples)
    one_axes = [idx for idx, dim in enumerate(dims) if dim == 1]
    if len(one_axes) != 1:
        raise ValueError(f"Cannot identify singleton feature axis from MAT shape {shape}.")
    return sample_axis, chan_axis, time_axis, one_axes[0]


def read_x_chunk(
    dataset: h5py.Dataset,
    start: int,
    stop: int,
    axes: tuple[int, int, int, int],
) -> np.ndarray:
    sample_axis, chan_axis, time_axis, feature_axis = axes
    selection = [slice(None)] * dataset.ndim
    selection[sample_axis] = slice(start, stop)
    raw = np.asarray(dataset[tuple(selection)], dtype=np.float32)
    x = np.transpose(raw, [sample_axis, chan_axis, time_axis, feature_axis])
    x = np.squeeze(x, axis=-1)
    return x


def band_masks(fs: int, window_samples: int) -> list[np.ndarray]:
    freqs = np.fft.rfftfreq(window_samples, d=1.0 / fs)
    masks = []
    for _, low, high, include_high in BANDS:
        if include_high:
            mask = (freqs >= low) & (freqs <= high)
        else:
            mask = (freqs >= low) & (freqs < high)
        if not np.any(mask):
            raise ValueError(f"No FFT bins found for band {low}-{high} Hz.")
        masks.append(mask)
    return masks


def compute_band_power(x: np.ndarray, fs: int, window_sec: float) -> np.ndarray:
    batch, chans, samples = x.shape
    window_samples = int(round(fs * window_sec))
    if samples % window_samples != 0:
        raise ValueError(f"{samples} samples is not divisible by {window_samples}.")

    n_windows = samples // window_samples
    xw = x.reshape(batch, chans, n_windows, window_samples)
    xw = xw - xw.mean(axis=-1, keepdims=True)

    taper = np.hanning(window_samples).astype(np.float32)
    fft = np.fft.rfft(xw * taper, axis=-1)
    psd = (np.abs(fft) ** 2).astype(np.float32)
    psd /= fs * np.sum(taper**2)

    masks = band_masks(fs, window_samples)
    out = np.empty((batch, chans, n_windows, len(BANDS)), dtype=np.float32)
    for band_idx, mask in enumerate(masks):
        out[..., band_idx] = psd[..., mask].sum(axis=-1)

    return np.transpose(out, (0, 1, 3, 2))


def compute_cov_corr(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = x - x.mean(axis=-1, keepdims=True)
    cov = np.matmul(centered, np.swapaxes(centered, 1, 2)) / (x.shape[-1] - 1)
    diag = np.clip(np.diagonal(cov, axis1=1, axis2=2), EPS, None)
    std = np.sqrt(diag)
    corr = cov / (std[:, :, None] * std[:, None, :] + EPS)
    tri = np.triu_indices(x.shape[1], k=1)
    return corr[:, tri[0], tri[1]], cov[:, tri[0], tri[1]]


def flatten_channel_band_time(values: np.ndarray, prefix: str) -> tuple[np.ndarray, list[str]]:
    names = []
    for chan in CHANNEL_NAMES:
        for band, _, _, _ in BANDS:
            for t_idx in range(values.shape[-1]):
                names.append(f"{prefix}_{chan}_{band}_t{t_idx + 1:02d}")
    return values.reshape(values.shape[0], -1), names


def flatten_pair_band_time(values: np.ndarray, prefix: str) -> tuple[np.ndarray, list[str]]:
    names = []
    for left, right in SYMMETRIC_PAIRS:
        pair = f"{left}_{right}"
        for band, _, _, _ in BANDS:
            for t_idx in range(values.shape[-1]):
                names.append(f"{prefix}_{pair}_{band}_t{t_idx + 1:02d}")
    return values.reshape(values.shape[0], -1), names


def flatten_channel_ratio_time(values: np.ndarray) -> tuple[np.ndarray, list[str]]:
    names = []
    for chan in CHANNEL_NAMES:
        for numerator, denominator in BAND_RATIO_PAIRS:
            for t_idx in range(values.shape[-1]):
                names.append(f"ratio_{chan}_{numerator}_over_{denominator}_t{t_idx + 1:02d}")
    return values.reshape(values.shape[0], -1), names


def flatten_band_stats(values: np.ndarray, prefix: str = "bandstat") -> tuple[np.ndarray, list[str]]:
    stat_names = ["mean", "std", "min", "max", "skew"]
    names = []
    for band, _, _, _ in BANDS:
        for stat in stat_names:
            for t_idx in range(values.shape[-1]):
                names.append(f"{prefix}_{band}_{stat}_t{t_idx + 1:02d}")
    return values.reshape(values.shape[0], -1), names


def flatten_frontal_alpha(values: np.ndarray) -> tuple[np.ndarray, list[str]]:
    names = []
    for left, right in FRONTAL_ALPHA_PAIRS:
        for t_idx in range(values.shape[-1]):
            names.append(f"faa_{right}_minus_{left}_alpha_t{t_idx + 1:02d}")
    return values.reshape(values.shape[0], -1), names


def connectivity_names(prefix: str) -> list[str]:
    names = []
    for left_idx, left in enumerate(CHANNEL_NAMES):
        for right in CHANNEL_NAMES[left_idx + 1 :]:
            names.append(f"{prefix}_{left}_{right}")
    return names


def extract_chunk_features(x: np.ndarray, fs: int, window_sec: float) -> tuple[np.ndarray, list[str]]:
    band_power = np.maximum(compute_band_power(x, fs=fs, window_sec=window_sec), EPS)
    log_power = np.log(band_power)
    de = 0.5 * np.log(2.0 * np.pi * np.e * band_power)

    channel_to_idx = {name: idx for idx, name in enumerate(CHANNEL_NAMES)}
    left_idx = [channel_to_idx[left] for left, _ in SYMMETRIC_PAIRS]
    right_idx = [channel_to_idx[right] for _, right in SYMMETRIC_PAIRS]

    dasm = de[:, left_idx, :, :] - de[:, right_idx, :, :]
    rasm = band_power[:, left_idx, :, :] / (band_power[:, right_idx, :, :] + EPS)
    corr, cov = compute_cov_corr(x)
    band_to_idx = {band: idx for idx, (band, _, _, _) in enumerate(BANDS)}
    ratio_blocks = []
    for numerator, denominator in BAND_RATIO_PAIRS:
        ratio_blocks.append(
            band_power[:, :, band_to_idx[numerator], :] / (band_power[:, :, band_to_idx[denominator], :] + EPS)
        )
    band_ratio = np.stack(ratio_blocks, axis=2)

    band_stats = np.stack(
        [
            log_power.mean(axis=1),
            log_power.std(axis=1),
            log_power.min(axis=1),
            log_power.max(axis=1),
            skew(log_power, axis=1, bias=False, nan_policy="omit"),
        ],
        axis=2,
    )
    band_stats = np.transpose(band_stats, (0, 1, 2, 3))

    frontal_left_idx = [channel_to_idx[left] for left, _ in FRONTAL_ALPHA_PAIRS]
    frontal_right_idx = [channel_to_idx[right] for _, right in FRONTAL_ALPHA_PAIRS]
    alpha_idx = band_to_idx["alpha"]
    frontal_alpha = log_power[:, frontal_right_idx, alpha_idx, :] - log_power[:, frontal_left_idx, alpha_idx, :]

    blocks: list[np.ndarray] = []
    names: list[str] = []

    for block, block_names in [
        flatten_channel_band_time(log_power, "logbp"),
        flatten_channel_band_time(de, "de"),
        flatten_channel_ratio_time(band_ratio),
        flatten_band_stats(band_stats),
        flatten_frontal_alpha(frontal_alpha),
        flatten_pair_band_time(dasm, "dasm"),
        flatten_pair_band_time(rasm, "rasm"),
        (corr, connectivity_names("corr")),
        (cov, connectivity_names("cov")),
    ]:
        blocks.append(block.astype(np.float32, copy=False))
        names.extend(block_names)

    features = np.concatenate(blocks, axis=1)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return features, names


def main() -> None:
    args = parse_args()
    info = pd.read_csv(args.info_csv)
    n_rows = len(info)

    parts = []
    feature_names: list[str] | None = None

    print(f"MAT file: {args.mat_file}")
    print(f"Info CSV: {args.info_csv}")
    print(f"Rows: {n_rows}")

    with h5py.File(args.mat_file, "r") as f:
        dataset = f["X"]
        axes = identify_axes(dataset.shape, n_rows=n_rows, n_chans=N_CHANS, n_samples=N_SAMPLES)
        print(f"Raw X shape: {dataset.shape}")
        print(f"Identified axes: sample={axes[0]}, channel={axes[1]}, time={axes[2]}, feature={axes[3]}")

        for start in range(0, n_rows, args.batch_size):
            stop = min(start + args.batch_size, n_rows)
            x = read_x_chunk(dataset, start, stop, axes)
            features, names = extract_chunk_features(x, fs=args.fs, window_sec=args.window_sec)
            if feature_names is None:
                feature_names = names
                print(f"Feature count: {len(feature_names)}")
            parts.append(features)
            print(f"Extracted rows {start:04d}-{stop - 1:04d}")

    if feature_names is None:
        raise RuntimeError("No features were extracted.")

    out = np.vstack(parts).astype(np.float32)
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"features": out}
    if "Y" in info.columns:
        payload["y"] = info["Y"].to_numpy(dtype=np.int64)
    if "fold" in info.columns:
        payload["fold"] = info["fold"].to_numpy(dtype=np.int64)
    np.savez_compressed(args.out_file, **payload)
    pd.DataFrame({"feature": feature_names}).to_csv(args.columns_file, index=False, encoding="utf-8-sig")

    print("\nSaved feature matrix:")
    print(args.out_file)
    print(f"Shape: {out.shape}")
    print("Saved feature names:")
    print(args.columns_file)


if __name__ == "__main__":
    main()
