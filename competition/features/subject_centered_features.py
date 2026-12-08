from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FEATURE_FILE = PROJECT_DIR / "data" / "processed" / "train_direction2_features.npz"
DEFAULT_COLUMNS_FILE = PROJECT_DIR / "data" / "processed" / "train_direction2_feature_columns.csv"
DEFAULT_INFO_CSV = PROJECT_DIR / "data" / "processed" / "train_info_folds.csv"
DEFAULT_OUT_FILE = PROJECT_DIR / "data" / "processed" / "train_direction2_features_subject_enhanced.npz"
DEFAULT_OUT_COLUMNS = PROJECT_DIR / "data" / "processed" / "train_direction2_feature_columns_subject_enhanced.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Append subject-centered and subject-rank feature variants.")
    parser.add_argument("--feature-file", type=Path, default=DEFAULT_FEATURE_FILE)
    parser.add_argument("--columns-file", type=Path, default=DEFAULT_COLUMNS_FILE)
    parser.add_argument("--info-csv", type=Path, default=DEFAULT_INFO_CSV)
    parser.add_argument("--out-file", type=Path, default=DEFAULT_OUT_FILE)
    parser.add_argument("--out-columns-file", type=Path, default=DEFAULT_OUT_COLUMNS)
    parser.add_argument("--include-original", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def subject_center_and_rank(features: np.ndarray, info: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    centered = np.empty_like(features, dtype=np.float32)
    ranks = np.empty_like(features, dtype=np.float32)
    for subject_id, part in info.groupby("subject_id", sort=False):
        idx = part.index.to_numpy(dtype=np.int64)
        block = features[idx].astype(np.float32, copy=False)
        centered[idx] = block - block.mean(axis=0, keepdims=True)
        if len(idx) > 1:
            block_rank = rankdata(block, axis=0, method="average")
            ranks[idx] = (block_rank - 1.0) / (len(idx) - 1.0)
        else:
            ranks[idx] = 0.5
        print(f"enhanced subject={subject_id} rows={len(idx)}")
    return centered, ranks


def enhance_features(
    feature_file: Path,
    columns_file: Path,
    info_csv: Path,
    out_file: Path,
    out_columns_file: Path,
    include_original: bool,
) -> None:
    info = pd.read_csv(info_csv)
    with np.load(feature_file) as data:
        features = data["features"].astype(np.float32)
    columns = pd.read_csv(columns_file)["feature"].astype(str).tolist()
    if features.shape[0] != len(info):
        raise ValueError(f"Feature rows ({features.shape[0]}) do not match info rows ({len(info)}).")
    if features.shape[1] != len(columns):
        raise ValueError("Feature column count mismatch.")

    centered, ranks = subject_center_and_rank(features, info)
    blocks = []
    out_columns = []
    if include_original:
        blocks.append(features)
        out_columns.extend(columns)
    blocks.extend([centered, ranks])
    out_columns.extend([f"sub_center_{name}" for name in columns])
    out_columns.extend([f"sub_rank_{name}" for name in columns])
    out = np.concatenate(blocks, axis=1).astype(np.float32)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_columns_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        features=out,
        source_feature_file=str(feature_file),
        source_columns_file=str(columns_file),
        info_csv=str(info_csv),
    )
    pd.DataFrame({"feature": out_columns}).to_csv(out_columns_file, index=False, encoding="utf-8-sig")
    out_file.with_suffix(out_file.suffix + ".json").write_text(
        json.dumps(
            {
                "source_feature_file": str(feature_file),
                "source_columns_file": str(columns_file),
                "info_csv": str(info_csv),
                "out_file": str(out_file),
                "out_columns_file": str(out_columns_file),
                "include_original": include_original,
                "n_features": int(out.shape[1]),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    enhance_features(
        args.feature_file,
        args.columns_file,
        args.info_csv,
        args.out_file,
        args.out_columns_file,
        args.include_original,
    )
    print(args.out_file)
    print(args.out_columns_file)


if __name__ == "__main__":
    main()
