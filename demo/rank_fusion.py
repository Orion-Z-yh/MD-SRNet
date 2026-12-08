"""Run the frozen Stage 6 fusion rule on one entirely synthetic eight-trial block."""

from __future__ import annotations

import math
from itertools import groupby


# Order follows the Stage 6 manifest. The two FBST variants are separate inputs.
WEIGHTS = {
    "fbcnet_de": 0.35,
    "fbcnet_logbpde": 0.20,
    "eegnet_rank_lam1": 0.15,
    "d2_v2": 0.05,
    "riemann_fb": 0.25,
}


def percentile_ranks(values):
    """Return ascending average ranks divided by the block length."""
    result = [0.0] * len(values)
    ordered = sorted(range(len(values)), key=values.__getitem__)
    first = 1
    for _, indices in groupby(ordered, key=values.__getitem__):
        tied = list(indices)
        average = (first + (len(tied) - 1) / 2) / len(values)
        for i in tied:
            result[i] = average
        first += len(tied)
    return result


def fuse_block(trial_ids, branch_probabilities):
    """Return (score, label) in input order. All rows are from one synthetic subject."""
    if len(trial_ids) != 8 or len(set(trial_ids)) != 8:
        raise ValueError("A block must contain eight distinct trials.")
    if set(branch_probabilities) != set(WEIGHTS):
        raise ValueError("All five Stage 6 branches are required.")
    ranks = {}
    for name, values in branch_probabilities.items():
        if len(values) != 8 or not all(math.isfinite(p) and 0 <= p <= 1 for p in values):
            raise ValueError(f"{name} must supply eight probabilities between zero and one.")
        clipped = [min(max(p, 1e-6), 1 - 1e-6) for p in values]
        ranks[name] = percentile_ranks(clipped)
    scores = [sum(WEIGHTS[name] * ranks[name][i] for name in WEIGHTS) for i in range(8)]
    order = sorted(range(8), key=lambda i: (-scores[i], trial_ids[i]))
    selected = set(order[:4])
    return [(score, int(i in selected)) for i, score in enumerate(scores)]


def synthetic_block():
    """Five invented probability series. No EEG data, IDs, or trained models are read."""
    return list(range(1, 9)), {
        "fbcnet_de":       [0.15, 0.75, 0.62, 0.34, 0.56, 0.82, 0.23, 0.56],
        "fbcnet_logbpde":  [0.28, 0.86, 0.42, 0.51, 0.36, 0.77, 0.18, 0.68],
        "eegnet_rank_lam1":[0.31, 0.67, 0.52, 0.47, 0.75, 0.72, 0.19, 0.38],
        "d2_v2":           [0.49, 0.54, 0.43, 0.45, 0.60, 0.58, 0.40, 0.52],
        "riemann_fb":      [0.27, 0.70, 0.38, 0.46, 0.77, 0.67, 0.21, 0.53],
    }


def main():
    ids, columns = synthetic_block()
    decisions = fuse_block(ids, columns)
    print("Stage 6 rank fusion | synthetic block | 8 trials")
    print("trial   FBST-DE  FBST-LD  EEGNet  SASF  RF-TSP   fused rank   label")
    for i in sorted(range(8), key=lambda j: (-decisions[j][0], ids[j])):
        raw = [columns[name][i] for name in WEIGHTS]
        score, label = decisions[i]
        print(f"{ids[i]:>5}   {raw[0]:>7.2f}  {raw[1]:>7.2f}  {raw[2]:>6.2f}  "
              f"{raw[3]:>4.2f}  {raw[4]:>6.2f}   {score:>10.5f}   {label:>5}")
    print("Labels: 1 = positive, 0 = neutral. No ground truth or accuracy is shown.")


if __name__ == "__main__":
    main()
