from __future__ import annotations

import numpy as np


EPS = 1e-6


def spd_sqrt_inv(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals, vecs = np.linalg.eigh((matrix + matrix.T) / 2.0)
    vals = np.clip(vals, EPS, None)
    sqrt = (vecs * np.sqrt(vals)[None, :]) @ vecs.T
    inv_sqrt = (vecs * (1.0 / np.sqrt(vals))[None, :]) @ vecs.T
    return sqrt.astype(np.float32), inv_sqrt.astype(np.float32)


def logm_spd(matrix: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh((matrix + matrix.T) / 2.0)
    vals = np.clip(vals, EPS, None)
    return ((vecs * np.log(vals)[None, :]) @ vecs.T).astype(np.float32)


def vectorize_symmetric(matrix: np.ndarray) -> np.ndarray:
    tri = np.triu_indices(matrix.shape[0])
    out = matrix[tri].astype(np.float32, copy=True)
    off = tri[0] != tri[1]
    out[off] *= np.sqrt(2.0)
    return out


def fit_reference(covariances: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    # covariances: rows, bands, channels, channels
    refs = []
    for band_idx in range(covariances.shape[1]):
        ref = covariances[train_mask, band_idx].mean(axis=0)
        ref = (ref + ref.T) / 2.0
        trace = np.trace(ref) / ref.shape[0]
        ref = ref + EPS * trace * np.eye(ref.shape[0], dtype=np.float32)
        refs.append(ref.astype(np.float32))
    return np.stack(refs, axis=0)


def tangent_transform(covariances: np.ndarray, references: np.ndarray) -> np.ndarray:
    features = []
    for band_idx in range(covariances.shape[1]):
        _, inv_sqrt = spd_sqrt_inv(references[band_idx])
        band_features = []
        for cov in covariances[:, band_idx]:
            projected = inv_sqrt @ cov @ inv_sqrt
            band_features.append(vectorize_symmetric(logm_spd(projected)))
        features.append(np.vstack(band_features))
    return np.concatenate(features, axis=1).astype(np.float32)


def tangent_feature_names(band_names: list[str], n_channels: int) -> list[str]:
    tri = np.triu_indices(n_channels)
    names = []
    for band in band_names:
        for left, right in zip(tri[0], tri[1], strict=False):
            names.append(f"ts_{band}_c{left + 1:02d}_c{right + 1:02d}")
    return names

