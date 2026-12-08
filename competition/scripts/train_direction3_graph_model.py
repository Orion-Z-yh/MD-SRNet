from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from extract_direction2_features import BANDS, CHANNEL_NAMES, SYMMETRIC_PAIRS


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FEATURE_FILE = PROJECT_DIR / "data" / "processed" / "train_direction2_features.npz"
DEFAULT_COLUMNS_FILE = PROJECT_DIR / "data" / "processed" / "train_direction2_feature_columns.csv"
DEFAULT_INFO_CSV = PROJECT_DIR / "data" / "processed" / "train_info_folds.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "outputs"

N_TIME_WINDOWS = 10

CHANNEL_COORDS = {
    "FP1": (-0.3, 1.0),
    "FP2": (0.3, 1.0),
    "F7": (-1.0, 0.75),
    "F3": (-0.5, 0.75),
    "FZ": (0.0, 0.75),
    "F4": (0.5, 0.75),
    "F8": (1.0, 0.75),
    "FT7": (-1.0, 0.5),
    "FC3": (-0.5, 0.5),
    "FCZ": (0.0, 0.5),
    "FC4": (0.5, 0.5),
    "FT8": (1.0, 0.5),
    "T3": (-1.0, 0.25),
    "C3": (-0.5, 0.25),
    "CZ": (0.0, 0.25),
    "C4": (0.5, 0.25),
    "T4": (1.0, 0.25),
    "TP7": (-1.0, 0.0),
    "CP3": (-0.5, 0.0),
    "CPZ": (0.0, 0.0),
    "CP4": (0.5, 0.0),
    "TP8": (1.0, 0.0),
    "T5": (-1.0, -0.25),
    "P3": (-0.5, -0.25),
    "PZ": (0.0, -0.25),
    "P4": (0.5, -0.25),
    "T6": (1.0, -0.25),
    "O1": (-0.5, -0.5),
    "OZ": (0.0, -0.5),
    "O2": (0.5, -0.5),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a lightweight direction-3 graph branch from direction-2 channel-band features. "
            "This uses fixed graph propagation plus a small sklearn classifier, so it does not "
            "require PyTorch or TensorFlow."
        )
    )
    parser.add_argument("--feature-file", type=Path, default=DEFAULT_FEATURE_FILE)
    parser.add_argument("--columns-file", type=Path, default=DEFAULT_COLUMNS_FILE)
    parser.add_argument("--info-csv", type=Path, default=DEFAULT_INFO_CSV)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--feature-kind", choices=["logbp_de", "logbp", "de"], default="de")
    parser.add_argument("--adjacency", choices=["static", "local", "symmetry"], default="static")
    parser.add_argument("--distance-threshold", type=float, default=0.51)
    parser.add_argument("--propagation-depth", type=int, default=1)
    parser.add_argument("--drop-raw", action="store_true", help="Use only propagated graph features.")
    parser.add_argument("--model", choices=["mlp", "logreg"], default="mlp")
    parser.add_argument("--hidden-layers", default="64,32", help="Comma-separated MLP hidden sizes.")
    parser.add_argument("--alpha", type=float, default=1e-2)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def parse_hidden_layers(value: str) -> tuple[int, ...]:
    layers = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not layers:
        raise ValueError("--hidden-layers must contain at least one integer.")
    return layers


def build_estimator(args: argparse.Namespace):
    if args.model == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.1,
                        class_weight="balanced",
                        max_iter=args.max_iter,
                        solver="lbfgs",
                        random_state=args.random_state,
                    ),
                ),
            ]
        )

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=parse_hidden_layers(args.hidden_layers),
                    activation="relu",
                    solver="adam",
                    alpha=args.alpha,
                    batch_size=64,
                    learning_rate_init=1e-3,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=25,
                    max_iter=args.max_iter,
                    random_state=args.random_state,
                ),
            ),
        ]
    )


def selected_prefixes(feature_kind: str) -> list[str]:
    if feature_kind == "logbp_de":
        return ["logbp", "de"]
    return [feature_kind]


def load_node_features(feature_file: Path, columns_file: Path, feature_kind: str) -> np.ndarray:
    columns = pd.read_csv(columns_file)["feature"].astype(str).tolist()
    column_to_idx = {name: idx for idx, name in enumerate(columns)}

    selected_indices: list[int] = []
    for prefix in selected_prefixes(feature_kind):
        for channel in CHANNEL_NAMES:
            for band, _, _, _ in BANDS:
                for time_idx in range(1, N_TIME_WINDOWS + 1):
                    name = f"{prefix}_{channel}_{band}_t{time_idx:02d}"
                    if name not in column_to_idx:
                        raise KeyError(f"Missing feature column: {name}")
                    selected_indices.append(column_to_idx[name])

    with np.load(feature_file) as data:
        features = data["features"].astype(np.float32)

    x = features[:, selected_indices]
    n_prefixes = len(selected_prefixes(feature_kind))
    node_width = n_prefixes * len(BANDS) * N_TIME_WINDOWS
    return x.reshape(x.shape[0], len(CHANNEL_NAMES), node_width)


def build_adjacency(mode: str, distance_threshold: float) -> tuple[np.ndarray, pd.DataFrame]:
    channel_to_idx = {name: idx for idx, name in enumerate(CHANNEL_NAMES)}
    adjacency = np.zeros((len(CHANNEL_NAMES), len(CHANNEL_NAMES)), dtype=np.float32)
    edges: list[dict[str, str]] = []

    def add_edge(left: str, right: str, edge_type: str) -> None:
        left_idx = channel_to_idx[left]
        right_idx = channel_to_idx[right]
        if left_idx == right_idx or adjacency[left_idx, right_idx] > 0:
            return
        adjacency[left_idx, right_idx] = 1.0
        adjacency[right_idx, left_idx] = 1.0
        edges.append({"source": left, "target": right, "edge_type": edge_type})

    if mode in {"static", "local"}:
        for i, left in enumerate(CHANNEL_NAMES):
            left_xy = np.asarray(CHANNEL_COORDS[left], dtype=np.float32)
            for right in CHANNEL_NAMES[i + 1 :]:
                right_xy = np.asarray(CHANNEL_COORDS[right], dtype=np.float32)
                distance = float(np.linalg.norm(left_xy - right_xy))
                if distance <= distance_threshold:
                    add_edge(left, right, "local")

    if mode in {"static", "symmetry"}:
        for left, right in SYMMETRIC_PAIRS:
            add_edge(left, right, "symmetry")

    adjacency_with_self = adjacency + np.eye(len(CHANNEL_NAMES), dtype=np.float32)
    degree = adjacency_with_self.sum(axis=1)
    inv_sqrt_degree = np.diag(1.0 / np.sqrt(np.clip(degree, 1e-8, None)))
    normalized = inv_sqrt_degree @ adjacency_with_self @ inv_sqrt_degree
    return normalized.astype(np.float32), pd.DataFrame(edges)


def graph_propagate(
    node_features: np.ndarray,
    adjacency: np.ndarray,
    depth: int,
    include_raw: bool,
) -> np.ndarray:
    if depth < 1:
        raise ValueError("--propagation-depth must be >= 1.")

    parts = [node_features] if include_raw else []
    current = node_features
    for _ in range(depth):
        current = np.einsum("ij,njf->nif", adjacency, current, optimize=True)
        parts.append(current)

    graph_features = np.concatenate(parts, axis=2)
    return graph_features.reshape(graph_features.shape[0], -1).astype(np.float32)


def apply_top4_per_subject(df: pd.DataFrame, prob_col: str) -> pd.DataFrame:
    out = df.copy()
    out["pred_top4"] = 0
    for _, part in out.groupby(["fold", "subject_id"], sort=False):
        top_idx = part.sort_values(prob_col, ascending=False).head(4).index
        out.loc[top_idx, "pred_top4"] = 1
    return out


def score_trials(df: pd.DataFrame, prob_col: str) -> dict[str, float]:
    pred_05 = (df[prob_col] >= 0.5).astype(int)
    top4_df = apply_top4_per_subject(df, prob_col)
    return {
        "acc_05": accuracy_score(df["Y"], pred_05),
        "bacc_05": balanced_accuracy_score(df["Y"], pred_05),
        "acc_top4": accuracy_score(df["Y"], top4_df["pred_top4"]),
        "bacc_top4": balanced_accuracy_score(df["Y"], top4_df["pred_top4"]),
        "auc": roc_auc_score(df["Y"], df[prob_col]),
    }


def fold_scores(df: pd.DataFrame, prob_col: str) -> pd.DataFrame:
    rows = []
    for fold, part in df.groupby("fold", sort=True):
        row = {"fold": int(fold)}
        row.update(score_trials(part, prob_col))
        rows.append(row)
    return pd.DataFrame(rows)


def group_scores(df: pd.DataFrame, prob_col: str) -> pd.DataFrame:
    rows = []
    for group, part in df.groupby("clinical_group", sort=True):
        row = {"clinical_group": group}
        row.update(score_trials(part, prob_col))
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_to_trial(window_pred: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["subject_id", "clinical_group", "trial_id", "video_id", "Y", "emotion_name", "fold"]
    trial = (
        window_pred.groupby(group_cols, sort=False)
        .agg(prob_pos=("prob_pos", "mean"), n_windows=("window_id", "count"))
        .reset_index()
    )
    trial = apply_top4_per_subject(trial, "prob_pos")
    trial["pred_05"] = (trial["prob_pos"] >= 0.5).astype(int)
    return trial


def main() -> None:
    args = parse_args()
    info = pd.read_csv(args.info_csv)
    node_features = load_node_features(args.feature_file, args.columns_file, args.feature_kind)
    adjacency, edge_table = build_adjacency(args.adjacency, args.distance_threshold)
    x = graph_propagate(
        node_features,
        adjacency,
        depth=args.propagation_depth,
        include_raw=not args.drop_raw,
    )

    if len(info) != x.shape[0]:
        raise ValueError(f"Feature rows ({x.shape[0]}) do not match info rows ({len(info)}).")

    y = info["Y"].to_numpy(dtype=np.int64)
    folds = sorted(info["fold"].unique())
    tag = args.tag or f"{args.feature_kind}_{args.model}_d{args.propagation_depth}"

    pred_parts = []
    print(f"Feature file: {args.feature_file}")
    print(f"Feature kind: {args.feature_kind}")
    print(f"Node feature shape: {node_features.shape}")
    print(f"Graph feature shape: {x.shape}")
    print(f"Adjacency mode: {args.adjacency}, edges={len(edge_table)}")
    print(f"Model: {args.model}")

    for fold in folds:
        train_mask = info["fold"].to_numpy() != fold
        val_mask = info["fold"].to_numpy() == fold
        estimator = build_estimator(args)

        print(f"\nTraining fold {fold}: train={train_mask.sum()}, val={val_mask.sum()}")
        estimator.fit(x[train_mask], y[train_mask])
        prob = estimator.predict_proba(x[val_mask])[:, 1]

        part = info.loc[val_mask].copy()
        part["prob_pos"] = prob
        part["pred_05"] = (part["prob_pos"] >= 0.5).astype(int)
        pred_parts.append(part)

    window_pred = pd.concat(pred_parts, ignore_index=True)
    trial_pred = aggregate_to_trial(window_pred)
    summary = fold_scores(trial_pred, "prob_pos")
    group_summary = group_scores(trial_pred, "prob_pos")

    out_dir = args.output_root / f"feature_direction3_graph_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    window_file = out_dir / "val_window_predictions.csv"
    trial_file = out_dir / "val_trial_predictions.csv"
    summary_file = out_dir / "trial_summary.csv"
    group_file = out_dir / "clinical_group_summary.csv"
    edge_file = out_dir / "adjacency_edges.csv"

    window_pred.to_csv(window_file, index=False, encoding="utf-8-sig")
    trial_pred.to_csv(trial_file, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_file, index=False, encoding="utf-8-sig")
    group_summary.to_csv(group_file, index=False, encoding="utf-8-sig")
    edge_table.to_csv(edge_file, index=False, encoding="utf-8-sig")

    print("\n===== Direction-3 graph model summary =====")
    print(summary)
    print("\nMean:")
    print(summary[["acc_05", "bacc_05", "acc_top4", "bacc_top4", "auc"]].mean())
    print("\nClinical group:")
    print(group_summary)
    print("\nSaved outputs:")
    print(window_file)
    print(trial_file)
    print(summary_file)
    print(group_file)
    print(edge_file)


if __name__ == "__main__":
    main()
