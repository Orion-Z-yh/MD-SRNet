from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from extract_direction2_features import BANDS, CHANNEL_NAMES
from train_direction3_graph_model import N_TIME_WINDOWS, build_adjacency


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FEATURE_FILE = PROJECT_DIR / "data" / "processed" / "train_direction2_features.npz"
DEFAULT_COLUMNS_FILE = PROJECT_DIR / "data" / "processed" / "train_direction2_feature_columns.csv"
DEFAULT_INFO_CSV = PROJECT_DIR / "data" / "processed" / "train_info_folds.csv"
DEFAULT_TEST_FEATURE_FILE = PROJECT_DIR / "data" / "processed" / "test_direction2_features.npz"
DEFAULT_TEST_COLUMNS_FILE = PROJECT_DIR / "data" / "processed" / "test_direction2_feature_columns.csv"
DEFAULT_TEST_INFO_CSV = PROJECT_DIR / "data" / "processed" / "test_info_10s.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "outputs"
DEFAULT_STAGE6_OOF = (
    PROJECT_DIR
    / "outputs"
    / "stage6_fbcnet_like"
    / "rank_fusion"
    / "stage6_two_fbcnet_with_stage5_rank_s005"
    / "best_trial_predictions.csv"
)
DEFAULT_STAGE6_TEST = (
    PROJECT_DIR
    / "outputs"
    / "stage6_fbcnet_like"
    / "test_predictions"
    / "stage6_two_fbcnet_with_stage5_rank_s005"
    / "test_fused_trial_predictions.csv"
)


REGIONS = {
    "prefrontal": ["FP1", "FP2"],
    "frontal": ["F7", "F3", "FZ", "F4", "F8"],
    "frontocentral": ["FT7", "FC3", "FCZ", "FC4", "FT8"],
    "central": ["T3", "C3", "CZ", "C4", "T4"],
    "centroparietal": ["TP7", "CP3", "CPZ", "CP4", "TP8"],
    "parietal": ["T5", "P3", "PZ", "P4", "T6"],
    "occipital": ["O1", "OZ", "O2"],
}


def add_feature_augmentation_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("feature-level augmentation")
    group.add_argument(
        "--augment-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply lightweight feature-level augmentation to training batches only.",
    )
    group.add_argument(
        "--feature-noise-std",
        type=float,
        default=0.04,
        help="Gaussian noise std on standardized node features when augmentation is enabled.",
    )
    group.add_argument(
        "--node-dropout",
        type=float,
        default=0.08,
        help="Probability of masking all features for one EEG node in one training sample.",
    )
    group.add_argument(
        "--band-dropout",
        type=float,
        default=0.05,
        help="Probability of masking one frequency band across all nodes in one training sample.",
    )
    group.add_argument(
        "--feature-scale",
        type=float,
        default=0.05,
        help="Uniform per-sample multiplicative jitter range, e.g. 0.05 gives [0.95, 1.05].",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train an IAG-like direction-3 graph branch. "
            "This is a separate model from train_direction3_torch_gcn.py: it uses a small "
            "instance-adaptive graph mixed with a global learnable EEG graph, multi-order "
            "graph propagation, and region-aware pooling."
        )
    )
    parser.add_argument("--feature-file", type=Path, default=DEFAULT_FEATURE_FILE)
    parser.add_argument("--columns-file", type=Path, default=DEFAULT_COLUMNS_FILE)
    parser.add_argument("--info-csv", type=Path, default=DEFAULT_INFO_CSV)
    parser.add_argument("--test-feature-file", type=Path, default=DEFAULT_TEST_FEATURE_FILE)
    parser.add_argument("--test-columns-file", type=Path, default=DEFAULT_TEST_COLUMNS_FILE)
    parser.add_argument("--test-info-csv", type=Path, default=DEFAULT_TEST_INFO_CSV)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--feature-kind", choices=["de", "logbp", "logbp_de"], default="de")
    parser.add_argument(
        "--band-set",
        choices=["all", "high", "beta_gamma", "alpha_beta_gamma"],
        default="all",
    )
    parser.add_argument("--adjacency", choices=["static", "local", "symmetry"], default="static")
    parser.add_argument("--distance-threshold", type=float, default=0.51)
    parser.add_argument(
        "--graph-mode",
        choices=["global", "instance", "hybrid"],
        default="hybrid",
        help="global is DGCNN-like; instance is pure IAG; hybrid is the safer default.",
    )
    parser.add_argument("--instance-mix", type=float, default=0.08)
    parser.add_argument("--instance-dim", type=int, default=16)
    parser.add_argument("--instance-temperature", type=float, default=1.0)
    parser.add_argument(
        "--instance-bias",
        type=float,
        default=-2.5,
        help="Negative bias keeps generated sample graphs sparse on this small dataset.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Keep the strongest K non-self edges per node before symmetrizing. Use 0 to disable.",
    )
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--cheb-order", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=7e-3)
    parser.add_argument("--global-prior-weight", type=float, default=2e-3)
    parser.add_argument("--instance-prior-weight", type=float, default=5e-4)
    parser.add_argument("--sparsity-weight", type=float, default=3e-4)
    parser.add_argument(
        "--residual-adapter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train graph branch as a residual adapter on frozen Stage6 scores instead of an independent classifier.",
    )
    parser.add_argument("--base-oof-file", type=Path, default=DEFAULT_STAGE6_OOF)
    parser.add_argument("--base-test-file", type=Path, default=DEFAULT_STAGE6_TEST)
    parser.add_argument(
        "--alpha-max",
        type=float,
        choices=[0.05, 0.10],
        default=0.05,
        help="Residual cap: final_score = base_score + alpha * tanh(residual).",
    )
    parser.add_argument(
        "--raw-alpha-init",
        type=float,
        default=-4.0,
        help="Initial raw alpha before sigmoid; -4 starts with a very small residual.",
    )
    parser.add_argument(
        "--ranking-loss-weight",
        type=float,
        default=0.0,
        help="Optional pairwise subject-level ranking loss weight. Suggested search: 0.1, 0.3, 0.5, 1.0.",
    )
    parser.add_argument(
        "--ranking-tau",
        type=float,
        default=1.0,
        help="Temperature for pairwise ranking loss: -log(sigmoid((pos - neg) / tau)).",
    )
    parser.add_argument(
        "--subject-graph",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Mix static, global, and subject-adaptive channel-correlation graphs.",
    )
    parser.add_argument("--subject-static-weight", type=float, default=0.4)
    parser.add_argument("--subject-global-weight", type=float, default=0.3)
    parser.add_argument("--subject-adaptive-weight", type=float, default=0.3)
    parser.add_argument(
        "--subject-instance-mix",
        type=float,
        default=0.0,
        help="Optional instance graph mix after subject graph is stable; keep 0.0 first, try 0.05 later.",
    )
    parser.add_argument(
        "--subject-graph-shrinkage",
        type=float,
        default=0.20,
        help="Shrink subject correlation graph toward the static prior before top-k.",
    )
    parser.add_argument(
        "--subject-centered-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Append subject-centered and within-subject trial-rank node features.",
    )
    add_feature_augmentation_args(parser)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--predict-test", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "cuda":
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def selected_prefixes(feature_kind: str) -> list[str]:
    if feature_kind == "logbp_de":
        return ["logbp", "de"]
    return [feature_kind]


def selected_bands(band_set: str) -> list[tuple[str, float, float, bool]]:
    if band_set == "all":
        return BANDS
    names_by_set = {
        "high": {"alpha", "beta", "gamma"},
        "alpha_beta_gamma": {"alpha", "beta", "gamma"},
        "beta_gamma": {"beta", "gamma"},
    }
    names = names_by_set[band_set]
    return [band for band in BANDS if band[0] in names]


def load_node_features(feature_file: Path, columns_file: Path, feature_kind: str, band_set: str) -> np.ndarray:
    columns = pd.read_csv(columns_file)["feature"].astype(str).tolist()
    column_to_idx = {name: idx for idx, name in enumerate(columns)}
    bands = selected_bands(band_set)

    selected_indices: list[int] = []
    for channel in CHANNEL_NAMES:
        for prefix in selected_prefixes(feature_kind):
            for band, _, _, _ in bands:
                for time_idx in range(1, N_TIME_WINDOWS + 1):
                    name = f"{prefix}_{channel}_{band}_t{time_idx:02d}"
                    if name not in column_to_idx:
                        raise KeyError(f"Missing feature column: {name}")
                    selected_indices.append(column_to_idx[name])

    with np.load(feature_file) as data:
        features = data["features"].astype(np.float32)

    x = features[:, selected_indices]
    node_width = len(selected_prefixes(feature_kind)) * len(bands) * N_TIME_WINDOWS
    return x.reshape(x.shape[0], len(CHANNEL_NAMES), node_width).astype(np.float32)


def detect_score_column(df: pd.DataFrame) -> str:
    for col in ("prob_pos", "prob", "score"):
        if col in df.columns:
            return col
    raise ValueError("Base score file must contain one of: prob_pos, prob, score.")


def load_base_trial_scores(base_file: Path, info: pd.DataFrame) -> np.ndarray:
    base = pd.read_csv(base_file, encoding="utf-8-sig")
    if "subject_id" not in base.columns and "user_id" in base.columns:
        base = base.rename(columns={"user_id": "subject_id"})
    if "subject_id" not in info.columns and "user_id" in info.columns:
        info = info.rename(columns={"user_id": "subject_id"})

    score_col = detect_score_column(base)
    key_cols = ["subject_id", "trial_id"]
    if "fold" in info.columns and "fold" in base.columns:
        key_cols = ["fold", *key_cols]
    missing = set(key_cols + [score_col]) - set(base.columns)
    if missing:
        raise ValueError(f"{base_file} is missing columns: {sorted(missing)}")

    row_index = pd.DataFrame({"_row": np.arange(len(info), dtype=np.int64)})
    for col in key_cols:
        row_index[col] = info[col].to_numpy()
    merged = row_index.merge(base[key_cols + [score_col]], on=key_cols, how="left", validate="many_to_one")
    if merged[score_col].isna().any():
        bad = merged.loc[merged[score_col].isna(), key_cols].head(5).to_dict(orient="records")
        raise ValueError(f"Missing base scores for rows like: {bad}")
    return merged.sort_values("_row")[score_col].to_numpy(dtype=np.float32)


def append_subject_centered_features(x: np.ndarray, info: pd.DataFrame) -> np.ndarray:
    """Append trial-relative features computed only within each subject's 8 trials.

    Training rows are 10s windows, so trial-level ranks are computed from the mean
    feature tensor of each subject/trial and then broadcast back to the windows.
    """
    if "subject_id" not in info.columns or "trial_id" not in info.columns:
        raise ValueError("Subject-centered features require subject_id and trial_id.")
    centered = np.empty_like(x, dtype=np.float32)
    ranked = np.empty_like(x, dtype=np.float32)
    flat_width = x.shape[1] * x.shape[2]

    for _, subject_index in info.groupby("subject_id", sort=False).groups.items():
        subject_rows = np.asarray(list(subject_index), dtype=np.int64)
        subject_info = info.iloc[subject_rows]
        trial_ids = list(pd.unique(subject_info["trial_id"]))
        trial_means = []
        for trial_id in trial_ids:
            trial_rows = subject_rows[subject_info["trial_id"].to_numpy() == trial_id]
            trial_means.append(x[trial_rows].mean(axis=0))
        trial_means_arr = np.stack(trial_means, axis=0).astype(np.float32)
        subject_mean = trial_means_arr.mean(axis=0, keepdims=False)

        flat_trial = trial_means_arr.reshape(len(trial_ids), flat_width)
        rank_flat = pd.DataFrame(flat_trial).rank(axis=0, method="average", pct=True).to_numpy(dtype=np.float32)
        rank_arr = rank_flat.reshape(trial_means_arr.shape)
        trial_to_rank = {trial_id: rank_arr[idx] for idx, trial_id in enumerate(trial_ids)}

        centered[subject_rows] = x[subject_rows] - subject_mean
        for trial_id in trial_ids:
            trial_rows = subject_rows[subject_info["trial_id"].to_numpy() == trial_id]
            ranked[trial_rows] = trial_to_rank[trial_id]

    return np.concatenate([x, centered, ranked], axis=-1).astype(np.float32)


def channel_correlation_adjacency(node_features: np.ndarray) -> np.ndarray:
    corr = np.corrcoef(node_features.astype(np.float64))
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.abs(corr).astype(np.float32)
    np.fill_diagonal(corr, 0.0)
    return corr


def topk_symmetrize(adjacency: np.ndarray, top_k: int) -> np.ndarray:
    out = np.nan_to_num(adjacency.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    out = np.maximum(out, 0.0)
    np.fill_diagonal(out, 0.0)
    if 0 < top_k < out.shape[0] - 1:
        mask = np.zeros_like(out, dtype=np.float32)
        for row in range(out.shape[0]):
            idx = np.argpartition(out[row], -top_k)[-top_k:]
            mask[row, idx] = 1.0
        out = out * mask
    out = (out + out.T) / 2.0
    np.fill_diagonal(out, 0.0)
    return out.astype(np.float32)


def build_subject_adjacencies_by_sample(
    x: np.ndarray,
    info: pd.DataFrame,
    static_adjacency: np.ndarray,
    *,
    top_k: int,
    shrinkage: float,
) -> np.ndarray:
    if "subject_id" not in info.columns or "trial_id" not in info.columns:
        raise ValueError("Subject-adaptive graph requires subject_id and trial_id.")
    subject_to_adj: dict[str, np.ndarray] = {}
    static = topk_symmetrize(static_adjacency.astype(np.float32), top_k)

    for subject_id, subject_index in info.groupby("subject_id", sort=False).groups.items():
        subject_rows = np.asarray(list(subject_index), dtype=np.int64)
        subject_info = info.iloc[subject_rows]
        trial_adj = []
        for trial_id in pd.unique(subject_info["trial_id"]):
            trial_rows = subject_rows[subject_info["trial_id"].to_numpy() == trial_id]
            trial_features = x[trial_rows].mean(axis=0)
            trial_adj.append(channel_correlation_adjacency(trial_features))
        subject_adj = np.mean(np.stack(trial_adj, axis=0), axis=0)
        subject_adj = (1.0 - shrinkage) * subject_adj + shrinkage * static
        subject_to_adj[str(subject_id)] = topk_symmetrize(subject_adj, top_k)

    out = np.empty((len(info), len(CHANNEL_NAMES), len(CHANNEL_NAMES)), dtype=np.float32)
    for idx, subject_id in enumerate(info["subject_id"].astype(str).to_numpy()):
        out[idx] = subject_to_adj[subject_id]
    return out


def inverse_sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 1e-4, 1.0 - 1e-4)
    return np.log(x / (1.0 - x))


def channel_regions() -> list[torch.Tensor]:
    channel_to_idx = {name: idx for idx, name in enumerate(CHANNEL_NAMES)}
    return [torch.tensor([channel_to_idx[name] for name in names], dtype=torch.long) for names in REGIONS.values()]


def standardize_by_train(x: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    mean = x[train_mask].mean(axis=(0, 1), keepdims=True)
    std = x[train_mask].std(axis=(0, 1), keepdims=True)
    return ((x - mean) / np.clip(std, 1e-6, None)).astype(np.float32)


def standardize_train_and_optional_test(
    x: np.ndarray,
    x_test: np.ndarray | None,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    mean = x[train_mask].mean(axis=(0, 1), keepdims=True)
    std = np.clip(x[train_mask].std(axis=(0, 1), keepdims=True), 1e-6, None)
    x_fold = ((x - mean) / std).astype(np.float32)
    test_fold = None
    if x_test is not None:
        test_fold = ((x_test - mean) / std).astype(np.float32)
    return x_fold, test_fold


def validate_feature_augmentation_args(args: argparse.Namespace) -> None:
    if args.ranking_loss_weight < 0.0:
        raise ValueError("--ranking-loss-weight must be >= 0.")
    if args.ranking_tau <= 0.0:
        raise ValueError("--ranking-tau must be > 0.")
    if args.residual_adapter:
        if not args.base_oof_file.exists():
            raise FileNotFoundError(f"--base-oof-file not found: {args.base_oof_file}")
        if args.predict_test and not args.base_test_file.exists():
            raise FileNotFoundError(f"--base-test-file not found: {args.base_test_file}")
    if args.subject_graph:
        weights = [
            args.subject_static_weight,
            args.subject_global_weight,
            args.subject_adaptive_weight,
        ]
        if any(weight < 0.0 for weight in weights):
            raise ValueError("Subject graph weights must be non-negative.")
        total = sum(weights)
        if total <= 0.0:
            raise ValueError("At least one subject graph weight must be positive.")
        if args.subject_instance_mix < 0.0 or args.subject_instance_mix >= 1.0:
            raise ValueError("--subject-instance-mix must be in [0, 1).")
        if args.subject_graph_shrinkage < 0.0 or args.subject_graph_shrinkage > 1.0:
            raise ValueError("--subject-graph-shrinkage must be in [0, 1].")
    if not args.augment_features:
        return
    for name in ("node_dropout", "band_dropout"):
        value = float(getattr(args, name))
        if value < 0.0 or value >= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1).")
    if args.feature_noise_std < 0.0:
        raise ValueError("--feature-noise-std must be >= 0.")
    if args.feature_scale < 0.0 or args.feature_scale >= 1.0:
        raise ValueError("--feature-scale must be in [0, 1).")


def augment_node_features(x: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    if not args.augment_features:
        return x
    if x.ndim != 3:
        raise ValueError(f"Expected node features shaped (batch, nodes, features), got {tuple(x.shape)}.")

    out = x
    if args.feature_scale > 0:
        low = 1.0 - float(args.feature_scale)
        high = 1.0 + float(args.feature_scale)
        scale = torch.empty((out.shape[0], 1, 1), device=out.device, dtype=out.dtype).uniform_(low, high)
        out = out * scale

    if args.feature_noise_std > 0:
        out = out + torch.randn_like(out) * float(args.feature_noise_std)

    if args.node_dropout > 0:
        keep = torch.rand((out.shape[0], out.shape[1], 1), device=out.device, dtype=out.dtype)
        out = out * (keep >= float(args.node_dropout)).to(out.dtype)

    if args.band_dropout > 0:
        n_prefixes = len(selected_prefixes(args.feature_kind))
        n_bands = len(selected_bands(args.band_set))
        expected_width = n_prefixes * n_bands * N_TIME_WINDOWS
        if out.shape[-1] != expected_width:
            raise ValueError(
                f"Band dropout expected node feature width {expected_width}, got {out.shape[-1]}."
            )
        shaped = out.reshape(out.shape[0], out.shape[1], n_prefixes, n_bands, N_TIME_WINDOWS)
        keep = torch.rand((out.shape[0], 1, 1, n_bands, 1), device=out.device, dtype=out.dtype)
        out = (shaped * (keep >= float(args.band_dropout)).to(out.dtype)).reshape_as(out)

    return out


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    subject_adjacency: np.ndarray | None = None,
) -> DataLoader:
    tensors = [torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))]
    if subject_adjacency is not None:
        tensors.append(torch.from_numpy(subject_adjacency.astype(np.float32)))
    dataset = TensorDataset(*tensors)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def make_train_loader(
    x: np.ndarray,
    y: np.ndarray,
    subject_codes: np.ndarray,
    base_scores: np.ndarray | None,
    subject_adjacency: np.ndarray | None,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    tensors = [
        torch.from_numpy(x),
        torch.from_numpy(y.astype(np.int64)),
        torch.from_numpy(subject_codes.astype(np.int64)),
    ]
    if base_scores is not None:
        tensors.append(torch.from_numpy(base_scores.astype(np.float32)))
    if subject_adjacency is not None:
        tensors.append(torch.from_numpy(subject_adjacency.astype(np.float32)))
    dataset = TensorDataset(*tensors)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def pairwise_subject_ranking_loss(logits: torch.Tensor, y: torch.Tensor, subjects: torch.Tensor, tau: float) -> torch.Tensor:
    if tau <= 0:
        raise ValueError("--ranking-tau must be > 0.")
    scores = logits[:, 1] - logits[:, 0]
    losses = []
    for subject in torch.unique(subjects):
        mask = subjects == subject
        pos_scores = scores[mask & (y == 1)]
        neg_scores = scores[mask & (y == 0)]
        if pos_scores.numel() == 0 or neg_scores.numel() == 0:
            continue
        diff = (pos_scores[:, None] - neg_scores[None, :]) / tau
        losses.append(-nn.functional.logsigmoid(diff).mean())
    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def pairwise_subject_score_ranking_loss(
    scores: torch.Tensor,
    y: torch.Tensor,
    subjects: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    if tau <= 0:
        raise ValueError("--ranking-tau must be > 0.")
    losses = []
    for subject in torch.unique(subjects):
        mask = subjects == subject
        pos_scores = scores[mask & (y == 1)]
        neg_scores = scores[mask & (y == 0)]
        if pos_scores.numel() == 0 or neg_scores.numel() == 0:
            continue
        diff = (pos_scores[:, None] - neg_scores[None, :]) / tau
        losses.append(-nn.functional.logsigmoid(diff).mean())
    if not losses:
        return scores.new_tensor(0.0)
    return torch.stack(losses).mean()


def mask_topk(adjacency: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k <= 0 or top_k >= adjacency.shape[-1] - 1:
        return adjacency
    _, idx = torch.topk(adjacency, k=top_k, dim=-1)
    mask = torch.zeros_like(adjacency).scatter_(-1, idx, 1.0)
    adjacency = adjacency * mask
    return (adjacency + adjacency.transpose(-1, -2)) / 2.0


def remove_self_edges(adjacency: torch.Tensor) -> torch.Tensor:
    if adjacency.ndim == 2:
        eye = torch.eye(adjacency.shape[0], device=adjacency.device)
    else:
        eye = torch.eye(adjacency.shape[1], device=adjacency.device).unsqueeze(0)
    return adjacency * (1.0 - eye)


class MultiOrderGraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, order: int) -> None:
        super().__init__()
        if order < 1:
            raise ValueError("--cheb-order must be >= 1.")
        self.order = order
        self.linears = nn.ModuleList([nn.Linear(in_dim, out_dim) for _ in range(order + 1)])

    def forward(self, x: torch.Tensor, adjacency_norm: torch.Tensor) -> torch.Tensor:
        supports = [x]
        current = x
        for _ in range(self.order):
            if adjacency_norm.ndim == 2:
                current = torch.einsum("ij,bjf->bif", adjacency_norm, current)
            else:
                current = torch.einsum("bij,bjf->bif", adjacency_norm, current)
            supports.append(current)

        out = self.linears[0](supports[0])
        for support, linear in zip(supports[1:], self.linears[1:]):
            out = out + linear(support)
        return out / math.sqrt(len(supports))


class IAGGraphBranch(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        cheb_order: int,
        dropout: float,
        static_adjacency: np.ndarray,
        graph_mode: str,
        instance_mix: float,
        instance_dim: int,
        instance_temperature: float,
        instance_bias: float,
        top_k: int,
        output_dim: int = 2,
        alpha_max: float = 0.05,
        raw_alpha_init: float = -4.0,
        use_subject_graph: bool = False,
        subject_static_weight: float = 0.4,
        subject_global_weight: float = 0.3,
        subject_adaptive_weight: float = 0.3,
        subject_instance_mix: float = 0.0,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("--num-layers must be >= 1.")
        if output_dim not in (1, 2):
            raise ValueError("output_dim must be 1 for residual adapter or 2 for classifier.")

        static_edges = (static_adjacency > 0).astype(np.float32)
        np.fill_diagonal(static_edges, 0.0)
        init_prob = np.full_like(static_edges, 0.02, dtype=np.float32)
        init_prob[static_edges > 0] = 0.25
        init_prob = (init_prob + init_prob.T) / 2.0
        np.fill_diagonal(init_prob, 0.0)

        self.graph_mode = graph_mode
        self.instance_mix = instance_mix
        self.instance_temperature = instance_temperature
        self.instance_bias = instance_bias
        self.top_k = top_k
        self.output_dim = output_dim
        self.alpha_max = float(alpha_max)
        self.use_subject_graph = use_subject_graph
        weight_sum = max(subject_static_weight + subject_global_weight + subject_adaptive_weight, 1e-6)
        self.subject_static_weight = float(subject_static_weight / weight_sum)
        self.subject_global_weight = float(subject_global_weight / weight_sum)
        self.subject_adaptive_weight = float(subject_adaptive_weight / weight_sum)
        self.subject_instance_mix = float(subject_instance_mix)
        self.register_buffer("static_adjacency", torch.tensor(static_edges, dtype=torch.float32))
        self.global_logits = nn.Parameter(torch.tensor(inverse_sigmoid(init_prob), dtype=torch.float32))
        if output_dim == 1:
            self.raw_alpha = nn.Parameter(torch.tensor(float(raw_alpha_init), dtype=torch.float32))
        else:
            self.register_parameter("raw_alpha", None)

        self.node_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.instance_proj = nn.Sequential(
            nn.Linear(hidden_dim, instance_dim),
            nn.Tanh(),
            nn.Linear(instance_dim, instance_dim),
        )

        self.layers = nn.ModuleList(
            [MultiOrderGraphConv(hidden_dim, hidden_dim, cheb_order) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.region_indices = channel_regions()

        pooled_dim = hidden_dim * 2 + len(REGIONS) * hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def residual_alpha(self) -> torch.Tensor:
        if self.raw_alpha is None:
            return torch.tensor(0.0, device=self.global_logits.device)
        return self.alpha_max * torch.sigmoid(self.raw_alpha)

    def global_adjacency(self) -> torch.Tensor:
        logits = (self.global_logits + self.global_logits.T) / 2.0
        adjacency = remove_self_edges(torch.sigmoid(logits))
        return mask_topk(adjacency, self.top_k)

    def instance_adjacency(self, h: torch.Tensor) -> torch.Tensor:
        z = self.instance_proj(h)
        z = nn.functional.normalize(z, p=2, dim=-1)
        sim = torch.einsum("bid,bjd->bij", z, z) / max(self.instance_temperature, 1e-6)
        adjacency = remove_self_edges(torch.sigmoid(sim + self.instance_bias))
        adjacency = (adjacency + adjacency.transpose(1, 2)) / 2.0
        return mask_topk(adjacency, self.top_k)

    def adjacency(
        self,
        h: torch.Tensor,
        subject_adjacency: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        global_adj = self.global_adjacency()
        instance_adj = self.instance_adjacency(h)
        if self.use_subject_graph:
            if subject_adjacency is None:
                raise ValueError("subject_adjacency is required when --subject-graph is enabled.")
            subject_adjacency = subject_adjacency.to(device=h.device, dtype=h.dtype)
            static_adj = self.static_adjacency.to(device=h.device, dtype=h.dtype)
            effective = (
                self.subject_static_weight * static_adj.unsqueeze(0)
                + self.subject_global_weight * global_adj.unsqueeze(0)
                + self.subject_adaptive_weight * subject_adjacency
            )
            if self.subject_instance_mix > 0:
                effective = (1.0 - self.subject_instance_mix) * effective + self.subject_instance_mix * instance_adj
        elif self.graph_mode == "global":
            effective = global_adj
        elif self.graph_mode == "instance":
            effective = instance_adj
        else:
            effective = (1.0 - self.instance_mix) * global_adj.unsqueeze(0) + self.instance_mix * instance_adj
        return effective, global_adj, instance_adj

    def normalized_adjacency(self, adjacency: torch.Tensor) -> torch.Tensor:
        if adjacency.ndim == 2:
            adjacency = adjacency + torch.eye(adjacency.shape[0], device=adjacency.device)
        else:
            eye = torch.eye(adjacency.shape[1], device=adjacency.device).unsqueeze(0)
            adjacency = adjacency + eye
        degree = adjacency.sum(dim=-1).clamp_min(1e-6)
        inv_sqrt = torch.rsqrt(degree)
        if adjacency.ndim == 2:
            return inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
        return inv_sqrt[:, :, None] * adjacency * inv_sqrt[:, None, :]

    def graph_regularization(
        self,
        h: torch.Tensor,
        global_prior_weight: float,
        instance_prior_weight: float,
        sparsity_weight: float,
        subject_adjacency: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, global_adj, instance_adj = self.adjacency(h, subject_adjacency)
        reg = h.new_tensor(0.0)
        if global_prior_weight > 0:
            reg = reg + global_prior_weight * torch.mean((global_adj - self.static_adjacency) ** 2)
        use_instance_reg = (not self.use_subject_graph) or self.subject_instance_mix > 0.0
        if instance_prior_weight > 0 and use_instance_reg:
            reg = reg + instance_prior_weight * torch.mean(
                (instance_adj - self.static_adjacency.unsqueeze(0)) ** 2
            )
        if sparsity_weight > 0:
            sparse_terms = torch.mean(global_adj)
            if use_instance_reg:
                sparse_terms = sparse_terms + torch.mean(instance_adj)
            reg = reg + sparsity_weight * sparse_terms
        return reg

    def pool(self, h: torch.Tensor) -> torch.Tensor:
        pooled = [h.mean(dim=1), h.amax(dim=1)]
        for region_idx in self.region_indices:
            idx = region_idx.to(h.device)
            pooled.append(h.index_select(dim=1, index=idx).mean(dim=1))
        return torch.cat(pooled, dim=1)

    def forward(self, x: torch.Tensor, subject_adjacency: torch.Tensor | None = None) -> torch.Tensor:
        h = self.node_encoder(x)
        effective_adj, _, _ = self.adjacency(h, subject_adjacency)
        adjacency_norm = self.normalized_adjacency(effective_adj)
        for layer, norm in zip(self.layers, self.norms):
            residual = h
            h = layer(h, adjacency_norm)
            h = norm(h)
            h = torch.relu(h)
            h = self.dropout(h)
            h = h + residual
        return self.classifier(self.pool(h))


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    x: np.ndarray,
    device: torch.device,
    batch_size: int,
    subject_adjacency: np.ndarray | None = None,
) -> np.ndarray:
    model.eval()
    probs = []
    loader = make_loader(
        x,
        np.zeros(len(x), dtype=np.int64),
        batch_size=batch_size,
        shuffle=False,
        subject_adjacency=subject_adjacency,
    )
    for batch in loader:
        xb = batch[0].to(device)
        adjb = batch[2].to(device) if len(batch) > 2 else None
        logits = model(xb, adjb)
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


@torch.no_grad()
def predict_residual_adapter(
    model: IAGGraphBranch,
    x: np.ndarray,
    base_scores: np.ndarray,
    device: torch.device,
    batch_size: int,
    subject_adjacency: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    final_scores = []
    residual_scores = []
    loader = make_loader(
        x,
        np.zeros(len(x), dtype=np.int64),
        batch_size=batch_size,
        shuffle=False,
        subject_adjacency=subject_adjacency,
    )
    offset = 0
    alpha = float(model.residual_alpha().detach().cpu())
    for batch in loader:
        xb = batch[0].to(device)
        adjb = batch[2].to(device) if len(batch) > 2 else None
        residual = model(xb, adjb).squeeze(-1)
        n = residual.shape[0]
        base = torch.from_numpy(base_scores[offset : offset + n].astype(np.float32)).to(device)
        final = base + model.residual_alpha() * torch.tanh(residual)
        residual_scores.append(residual.cpu().numpy())
        final_scores.append(final.clamp(1e-5, 1.0 - 1e-5).cpu().numpy())
        offset += n
    return np.concatenate(final_scores), np.concatenate(residual_scores), alpha


@torch.no_grad()
def mean_model_adjacencies(
    model: IAGGraphBranch,
    x: np.ndarray,
    device: torch.device,
    batch_size: int,
    subject_adjacency: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    effective_parts = []
    instance_parts = []
    loader = make_loader(
        x,
        np.zeros(len(x), dtype=np.int64),
        batch_size=batch_size,
        shuffle=False,
        subject_adjacency=subject_adjacency,
    )
    for batch in loader:
        xb = batch[0].to(device)
        adjb = batch[2].to(device) if len(batch) > 2 else None
        h = model.node_encoder(xb)
        effective, _, instance = model.adjacency(h, adjb)
        if effective.ndim == 3:
            effective = effective.mean(dim=0)
        effective_parts.append(effective.cpu().numpy())
        instance_parts.append(instance.mean(dim=0).cpu().numpy())
    return np.mean(effective_parts, axis=0), np.mean(instance_parts, axis=0)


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


def aggregate_test_to_trial(window_pred: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["subject_id", "trial_id"]
    agg = {"prob_pos": ("prob_pos", "mean")}
    for col in ["user_id", "video_id", "source_file", "source_parent", "source_format"]:
        if col in window_pred.columns:
            agg[col] = (col, "first")
    if "window_id" in window_pred.columns:
        agg["n_windows"] = ("window_id", "count")
    trial = window_pred.groupby(group_cols, as_index=False, sort=False).agg(**agg)
    trial["pred_top4"] = 0
    for _, part in trial.groupby("subject_id", sort=False):
        top_idx = part.sort_values(["prob_pos", "trial_id"], ascending=[False, True]).head(4).index
        trial.loc[top_idx, "pred_top4"] = 1
    trial["pred_05"] = (trial["prob_pos"] >= 0.5).astype(int)
    clipped = np.clip(trial["prob_pos"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    trial["logit"] = np.log(clipped / (1.0 - clipped))
    return trial


def train_one_fold(
    x: np.ndarray,
    x_test: np.ndarray | None,
    y: np.ndarray,
    info: pd.DataFrame,
    test_info: pd.DataFrame | None,
    base_scores: np.ndarray | None,
    test_base_scores: np.ndarray | None,
    fold: int,
    args: argparse.Namespace,
    static_adjacency: np.ndarray,
    device: torch.device,
) -> tuple[pd.DataFrame, np.ndarray | None, np.ndarray, np.ndarray, pd.DataFrame]:
    train_mask = info["fold"].to_numpy() != fold
    val_mask = info["fold"].to_numpy() == fold
    x_fold, x_test_fold = standardize_train_and_optional_test(x, x_test, train_mask)
    subject_adjacency = None
    test_subject_adjacency = None
    if args.subject_graph:
        subject_adjacency = build_subject_adjacencies_by_sample(
            x_fold,
            info,
            static_adjacency,
            top_k=args.top_k,
            shrinkage=args.subject_graph_shrinkage,
        )
        if x_test_fold is not None and test_info is not None:
            test_subject_adjacency = build_subject_adjacencies_by_sample(
                x_test_fold,
                test_info,
                static_adjacency,
                top_k=args.top_k,
                shrinkage=args.subject_graph_shrinkage,
            )

    train_x = x_fold[train_mask]
    train_y = y[train_mask]
    val_x = x_fold[val_mask]
    train_adj = subject_adjacency[train_mask] if subject_adjacency is not None else None
    val_adj = subject_adjacency[val_mask] if subject_adjacency is not None else None
    train_base = base_scores[train_mask] if base_scores is not None else None
    val_base = base_scores[val_mask] if base_scores is not None else None
    train_subject_codes = pd.factorize(info.loc[train_mask, "subject_id"], sort=True)[0].astype(np.int64)

    model = IAGGraphBranch(
        in_dim=x.shape[-1],
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        cheb_order=args.cheb_order,
        dropout=args.dropout,
        static_adjacency=static_adjacency,
        graph_mode=args.graph_mode,
        instance_mix=args.instance_mix,
        instance_dim=args.instance_dim,
        instance_temperature=args.instance_temperature,
        instance_bias=args.instance_bias,
        top_k=args.top_k,
        output_dim=1 if args.residual_adapter else 2,
        alpha_max=args.alpha_max,
        raw_alpha_init=args.raw_alpha_init,
        use_subject_graph=args.subject_graph,
        subject_static_weight=args.subject_static_weight,
        subject_global_weight=args.subject_global_weight,
        subject_adaptive_weight=args.subject_adaptive_weight,
        subject_instance_mix=args.subject_instance_mix,
    ).to(device)

    criterion: nn.Module
    if args.residual_adapter:
        criterion = nn.BCELoss()
    else:
        class_counts = np.bincount(train_y, minlength=2).astype(np.float32)
        class_weights = class_counts.sum() / np.clip(2.0 * class_counts, 1.0, None)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name == "raw_alpha":
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
    )
    loader = make_train_loader(
        train_x,
        train_y,
        train_subject_codes,
        train_base,
        train_adj,
        batch_size=args.batch_size,
        shuffle=True,
    )

    best_state = None
    best_auc = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history_rows = []

    epochs = min(args.epochs, 4) if args.smoke_test else args.epochs
    patience = min(args.patience, 3) if args.smoke_test else args.patience
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        ce_losses = []
        rank_losses = []
        reg_losses = []
        alpha_values = []
        for batch in loader:
            xb = batch[0].to(device)
            yb = batch[1].to(device)
            sb = batch[2].to(device)
            cursor = 3
            baseb = None
            if args.residual_adapter:
                baseb = batch[cursor].to(device)
                cursor += 1
            adjb = batch[cursor].to(device) if args.subject_graph else None
            xb_aug = augment_node_features(xb, args)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb_aug, adjb)
            h = model.node_encoder(xb_aug)
            if args.residual_adapter:
                residual = logits.squeeze(-1)
                final_score = baseb + model.residual_alpha() * torch.tanh(residual)
                ce_loss = criterion(final_score.clamp(1e-5, 1.0 - 1e-5), yb.float())
                rank_loss = pairwise_subject_score_ranking_loss(final_score, yb, sb, args.ranking_tau)
                alpha_values.append(float(model.residual_alpha().detach().cpu()))
            else:
                ce_loss = criterion(logits, yb)
                rank_loss = pairwise_subject_ranking_loss(logits, yb, sb, args.ranking_tau)
            reg_loss = model.graph_regularization(
                h,
                args.global_prior_weight,
                args.instance_prior_weight,
                args.sparsity_weight,
                adjb,
            )
            loss = ce_loss + float(args.ranking_loss_weight) * rank_loss + reg_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            ce_losses.append(float(ce_loss.detach().cpu()))
            rank_losses.append(float(rank_loss.detach().cpu()))
            reg_losses.append(float(reg_loss.detach().cpu()))

        if args.residual_adapter:
            if val_base is None:
                raise ValueError("Residual adapter validation requires base OOF scores.")
            val_prob, _, alpha_value = predict_residual_adapter(
                model,
                val_x,
                val_base,
                device=device,
                batch_size=args.batch_size,
                subject_adjacency=val_adj,
            )
        else:
            val_prob = predict_proba(
                model,
                val_x,
                device=device,
                batch_size=args.batch_size,
                subject_adjacency=val_adj,
            )
            alpha_value = math.nan
        val_auc = roc_auc_score(y[val_mask], val_prob)
        val_part = info.loc[val_mask].copy()
        val_part["prob_pos"] = val_prob
        val_trial = aggregate_to_trial(val_part)
        val_top4 = score_trials(val_trial, "prob_pos")["acc_top4"]
        if val_auc > best_auc + 1e-5:
            best_auc = val_auc
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        history_rows.append(
            {
                "fold": int(fold),
                "epoch": int(epoch),
                "loss": float(np.mean(losses)),
                "ce_loss": float(np.mean(ce_losses)),
                "ranking_loss": float(np.mean(rank_losses)),
                "graph_reg_loss": float(np.mean(reg_losses)),
                "alpha": float(np.mean(alpha_values)) if alpha_values else float(alpha_value),
                "val_window_auc": float(val_auc),
                "val_top4_acc": float(val_top4),
                "best_val_window_auc": float(best_auc),
                "best_epoch": int(best_epoch),
            }
        )
        if epoch == 1 or epoch % 20 == 0 or args.smoke_test:
            print(
                f"  epoch={epoch:03d} loss={np.mean(losses):.4f} "
                f"ce={np.mean(ce_losses):.4f} rank={np.mean(rank_losses):.4f} "
                f"val_window_auc={val_auc:.4f} val_top4={val_top4:.4f} "
                f"best={best_auc:.4f}@{best_epoch}"
            )
        if epochs_without_improvement >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    if args.residual_adapter:
        if val_base is None:
            raise ValueError("Residual adapter validation requires base OOF scores.")
        val_prob, val_residual, alpha_value = predict_residual_adapter(
            model,
            val_x,
            val_base,
            device=device,
            batch_size=args.batch_size,
            subject_adjacency=val_adj,
        )
    else:
        val_prob = predict_proba(
            model,
            val_x,
            device=device,
            batch_size=args.batch_size,
            subject_adjacency=val_adj,
        )
        val_residual = None
        alpha_value = math.nan
    part = info.loc[val_mask].copy()
    part["prob_pos"] = val_prob
    if args.residual_adapter:
        part["base_score"] = val_base
        part["gnn_residual"] = val_residual
        part["alpha"] = alpha_value
    part["pred_05"] = (part["prob_pos"] >= 0.5).astype(int)
    test_prob = None
    if x_test_fold is not None:
        if args.residual_adapter:
            if test_base_scores is None:
                raise ValueError("Residual adapter test prediction requires base test scores.")
            test_prob, _, _ = predict_residual_adapter(
                model,
                x_test_fold,
                test_base_scores,
                device=device,
                batch_size=args.batch_size,
                subject_adjacency=test_subject_adjacency,
            )
        else:
            test_prob = predict_proba(
                model,
                x_test_fold,
                device=device,
                batch_size=args.batch_size,
                subject_adjacency=test_subject_adjacency,
            )
    effective_adj, instance_adj = mean_model_adjacencies(
        model,
        val_x,
        device=device,
        batch_size=args.batch_size,
        subject_adjacency=val_adj,
    )
    print(f"  selected epoch={best_epoch}, best val_window_auc={best_auc:.4f}")
    return part, test_prob, effective_adj, instance_adj, pd.DataFrame(history_rows)


def save_adjacency_table(out_file: Path, adjacency: np.ndarray) -> None:
    edge_rows = []
    for i, left in enumerate(CHANNEL_NAMES):
        for j, right in enumerate(CHANNEL_NAMES):
            if i < j:
                edge_rows.append({"source": left, "target": right, "weight": float(adjacency[i, j])})
    pd.DataFrame(edge_rows).sort_values("weight", ascending=False).to_csv(
        out_file,
        index=False,
        encoding="utf-8-sig",
    )


def main() -> None:
    args = parse_args()
    validate_feature_augmentation_args(args)
    set_seed(args.random_state)
    device = choose_device(args.device)
    info = pd.read_csv(args.info_csv)
    x = load_node_features(args.feature_file, args.columns_file, args.feature_kind, args.band_set)
    y = info["Y"].to_numpy(dtype=np.int64)
    test_info = pd.read_csv(args.test_info_csv) if args.predict_test else None
    x_test = None
    if args.predict_test:
        x_test = load_node_features(args.test_feature_file, args.test_columns_file, args.feature_kind, args.band_set)
        if test_info is not None and len(test_info) != x_test.shape[0]:
            raise ValueError(f"Test feature rows ({x_test.shape[0]}) do not match test info rows ({len(test_info)}).")

    if len(info) != x.shape[0]:
        raise ValueError(f"Feature rows ({x.shape[0]}) do not match info rows ({len(info)}).")
    if args.subject_centered_features:
        x = append_subject_centered_features(x, info)
        if x_test is not None and test_info is not None:
            x_test = append_subject_centered_features(x_test, test_info)

    base_scores = None
    test_base_scores = None
    if args.residual_adapter:
        base_scores = load_base_trial_scores(args.base_oof_file, info)
        if args.predict_test and test_info is not None:
            test_base_scores = load_base_trial_scores(args.base_test_file, test_info)

    static_adjacency, edge_table = build_adjacency(args.adjacency, args.distance_threshold)
    static_adjacency = static_adjacency.copy()
    np.fill_diagonal(static_adjacency, 0.0)
    folds = sorted(info["fold"].unique())
    if args.smoke_test:
        folds = folds[:1]

    tag = args.tag or (
        f"{args.feature_kind}_"
        f"{args.band_set}_"
        f"iagv2_{args.graph_mode}_"
        f"m{int(args.instance_mix * 100):03d}_"
        f"k{args.top_k}_"
        f"h{args.hidden_dim}_l{args.num_layers}_o{args.cheb_order}"
    )
    if args.residual_adapter and args.tag is None:
        tag += f"_residual_a{str(args.alpha_max).replace('.', 'p')}"
    if args.subject_graph and args.tag is None:
        tag += "_subject_graph"
    if args.subject_centered_features and args.tag is None:
        tag += "_subject_centered"

    print(f"Feature file: {args.feature_file}")
    print(f"Feature kind: {args.feature_kind}")
    print(f"Band set: {args.band_set}")
    print(f"Node feature shape: {x.shape}")
    print(f"Adjacency: {args.adjacency}, static edges={len(edge_table)}")
    print(f"Graph mode: {args.graph_mode}, instance_mix={args.instance_mix}, top_k={args.top_k}")
    if args.residual_adapter:
        print(
            "Residual adapter: enabled, "
            f"base_oof={args.base_oof_file}, alpha_max={args.alpha_max}, raw_alpha_init={args.raw_alpha_init}"
        )
    else:
        print("Residual adapter: disabled")
    if args.subject_graph:
        print(
            "Subject graph: enabled, "
            f"A_eff={args.subject_static_weight:g}*A_static+"
            f"{args.subject_global_weight:g}*A_global+"
            f"{args.subject_adaptive_weight:g}*A_subject, "
            f"instance_mix={args.subject_instance_mix:g}, shrinkage={args.subject_graph_shrinkage:g}"
        )
    else:
        print("Subject graph: disabled")
    print(f"Subject-centered features: {'enabled' if args.subject_centered_features else 'disabled'}")
    if args.augment_features:
        print(
            "Feature augmentation: "
            f"noise_std={args.feature_noise_std}, "
            f"node_dropout={args.node_dropout}, "
            f"band_dropout={args.band_dropout}, "
            f"feature_scale={args.feature_scale}"
        )
    else:
        print("Feature augmentation: disabled")
    print(f"Device: {device}")

    pred_parts = []
    test_prob_parts = []
    effective_adjacencies = []
    instance_adjacencies = []
    history_parts = []
    for fold in folds:
        print(f"\nTraining fold {fold}")
        part, test_prob, effective_adj, instance_adj, history = train_one_fold(
            x,
            x_test,
            y,
            info,
            test_info,
            base_scores,
            test_base_scores,
            int(fold),
            args,
            static_adjacency,
            device,
        )
        pred_parts.append(part)
        if test_prob is not None:
            test_prob_parts.append(test_prob)
        effective_adjacencies.append(effective_adj)
        instance_adjacencies.append(instance_adj)
        history_parts.append(history)

    window_pred = pd.concat(pred_parts, ignore_index=True)
    trial_pred = aggregate_to_trial(window_pred)
    summary = fold_scores(trial_pred, "prob_pos")
    group_summary = group_scores(trial_pred, "prob_pos")

    out_dir = args.output_root / f"feature_direction3_iag_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    window_file = out_dir / "val_window_predictions.csv"
    trial_file = out_dir / "val_trial_predictions.csv"
    summary_file = out_dir / "trial_summary.csv"
    group_file = out_dir / "clinical_group_summary.csv"
    static_edges_file = out_dir / "static_adjacency_edges.csv"
    history_file = out_dir / "training_history.csv"

    window_pred.to_csv(window_file, index=False, encoding="utf-8-sig")
    trial_pred.to_csv(trial_file, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_file, index=False, encoding="utf-8-sig")
    group_summary.to_csv(group_file, index=False, encoding="utf-8-sig")
    edge_table.to_csv(static_edges_file, index=False, encoding="utf-8-sig")
    if history_parts:
        pd.concat(history_parts, ignore_index=True).to_csv(history_file, index=False, encoding="utf-8-sig")

    if args.predict_test and test_info is not None and test_prob_parts:
        test_window = test_info.copy()
        for idx, prob in enumerate(test_prob_parts, start=1):
            test_window[f"prob_fold{idx}"] = prob
        test_window["prob_pos"] = np.mean(np.vstack(test_prob_parts), axis=0)
        test_window["model_name"] = f"direction3_iag_{tag}"
        test_trial = aggregate_test_to_trial(test_window)
        test_window.to_csv(out_dir / "test_window_predictions.csv", index=False, encoding="utf-8-sig")
        test_trial.to_csv(out_dir / "test_trial_predictions.csv", index=False, encoding="utf-8-sig")

    mean_effective = np.mean(effective_adjacencies, axis=0)
    mean_instance = np.mean(instance_adjacencies, axis=0)
    np.save(out_dir / "effective_adjacency_mean.npy", mean_effective)
    np.save(out_dir / "instance_adjacency_mean.npy", mean_instance)
    save_adjacency_table(out_dir / "effective_adjacency_edges.csv", mean_effective)
    save_adjacency_table(out_dir / "instance_adjacency_edges.csv", mean_instance)
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False, default=str)

    print("\n===== Direction-3 IAG-like graph branch summary =====")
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
    print(history_file)
    if args.predict_test:
        print(out_dir / "test_trial_predictions.csv")
    print(out_dir / "effective_adjacency_edges.csv")
    print(out_dir / "instance_adjacency_edges.csv")


if __name__ == "__main__":
    main()
