"""
HyFactor-JEPA v2 vs LOF/IF on the SKAB anomaly benchmark.

This script is a template for running your HyFactor-JEPA v2 model and
classical LOF / Isolation Forest detectors on a labeled time-series
benchmark such as SKAB (Skoltech Anomaly Benchmark).

It expects an aggregated CSV with at least:

    - a time column (default: ``datetime``),
    - one numeric signal column to model (default: ``Volume Flow RateRMS``),
    - a binary anomaly label column (default: ``anomaly``).

You can obtain such a CSV from the official SKAB datasets on Kaggle
or GitHub (for example, ``alldata_skab.csv`` in the Kaggle benchmark),
and point ``--skab-path`` at it.

The script:

1. Windows the 1D signal into fixed-length segments (e.g. 48 points),
   labeling a window as anomalous if any time step within it is
   labeled anomalous.
2. Wraps these windows in the same ``DailyProfile`` /
   ``PatchedProfilesDataset`` pipeline used for the LCL smart-meter
   experiments.
3. Trains HyFactor-JEPA v2 on the windows.
4. Evaluates on a held-out validation split:
   - HyFactor combined factor error score,
   - LOF / Isolation Forest on raw window vectors,
   - LOF / Isolation Forest on HyFactor factor features,
   and reports ROC-AUC and Average Precision for each detector.
"""

from __future__ import annotations

import argparse
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import Subset

from jepa_smartmeter import (  # type: ignore[import]
    DailyProfile,
    normalize_profiles,
)
from factorized_jepa_smartmeter import (  # type: ignore[import]
    PatchedProfilesDataset,
)
from hyfactor_jepa_smartmeter_v2 import (  # type: ignore[import]
    HyFactorJEPAv2,
    compute_hyfactor_v2_errors_per_day,
    logmap0,
    train_hyfactor_jepa_v2,
)
from compare_hyfactor_v2_detectors import (  # type: ignore[import]
    run_lof_if_on_features,
)


def build_windows_from_skab(
    csv_path: str,
    time_col: str = "datetime",
    feature_col: str = "Volume Flow RateRMS",
    label_col: str = "anomaly",
    window_len: int = 48,
    stride: int = 24,
    sep: str = ",",
) -> Tuple[List[DailyProfile], np.ndarray]:
    """
    Load a SKAB-style CSV and turn it into windowed DailyProfile objects plus
    a binary anomaly label per window.

    A window is labeled anomalous (1) if any time step inside has label_col == 1.
    """
    df = pd.read_csv(csv_path, sep=sep)
    if time_col in df.columns:
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.sort_values(time_col)
    else:
        df = df.reset_index()
        df[time_col] = pd.RangeIndex(len(df))

    if feature_col not in df.columns:
        raise ValueError(f"Feature column '{feature_col}' not found in {csv_path}")
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in {csv_path}")

    x = df[feature_col].to_numpy(dtype=np.float32)
    y = df[label_col].to_numpy(dtype=np.int64)
    t = df[time_col].to_numpy()

    n = len(x)
    profiles: List[DailyProfile] = []
    labels: List[int] = []

    if window_len <= 0 or window_len > n:
        raise ValueError("window_len must be > 0 and <= length of series.")
    if stride <= 0:
        raise ValueError("stride must be > 0.")

    for start in range(0, n - window_len + 1, stride):
        end = start + window_len
        vals = x[start:end]
        window_label = int(y[start:end].max())
        # Treat each window as one "day" of a synthetic meter 'SKAB'
        meter_id = "SKAB"
        date = pd.Timestamp(t[start])
        profiles.append(
            DailyProfile(
                meter_id=meter_id,
                date=date,
                values=vals,
            )
        )
        labels.append(window_label)

    if not profiles:
        raise RuntimeError("No windows were created; check window_len/stride.")

    return profiles, np.asarray(labels, dtype=np.int64)


def compute_hyfactor_features(
    model: HyFactorJEPAv2,
    dataset: PatchedProfilesDataset,
    indices: Sequence[int],
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    """
    Compute HyFactor factor features for each window index:

        concat( mean_patches(z_loc),
                mean_patches(log(z_sea)),
                mean_patches(log(z_pop)) )
    """
    model.eval()
    subset = Subset(dataset, indices)
    loader = torch.utils.data.DataLoader(
        subset, batch_size=batch_size, shuffle=False, drop_last=False
    )

    feats: List[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            patches, meter_idx, dow, month, is_weekend = batch
            patches = patches.to(device)
            meter_idx = meter_idx.to(device)
            dow = dow.to(device)
            month = month.to(device)
            is_weekend = is_weekend.to(device)

            b_full = model.online_encoder(
                patches, meter_idx, dow, month, is_weekend, mask=None
            )
            u = model.target_encoder(
                patches, meter_idx, dow, month, is_weekend, mask=None
            )

            z_loc = model.loc_proj_ctx(b_full)
            z_sea_ctx, _, _ = model._seasonal_branch(b_full, u, meter_idx)
            z_pop_ctx, _, _ = model._population_branch(
                b_full, u, meter_idx, dow, is_weekend
            )

            q_sea = logmap0(z_sea_ctx, model.curvature)
            q_pop = logmap0(z_pop_ctx, model.curvature)

            loc_day = z_loc.mean(dim=1)
            sea_day = q_sea.mean(dim=1)
            pop_day = q_pop.mean(dim=1)

            f = torch.cat([loc_day, sea_day, pop_day], dim=-1)
            feats.append(f.cpu().numpy())

    return np.concatenate(feats, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate HyFactor-JEPA v2 and LOF/IF on a SKAB-style labeled "
            "time-series dataset using windowed segments."
        )
    )
    parser.add_argument("--skab-path", type=str, required=True, help="Path to SKAB CSV.")
    parser.add_argument("--time-col", type=str, default="datetime")
    parser.add_argument("--feature-col", type=str, default="Volume Flow RateRMS")
    parser.add_argument("--label-col", type=str, default="anomaly")
    parser.add_argument("--sep", type=str, default=";", help="CSV separator (default ';' for SKAB).")
    parser.add_argument("--window-len", type=int, default=48)
    parser.add_argument(
        "--stride",
        type=int,
        default=48,
        help="Window stride (default equal to window-len for non-overlapping windows).",
    )
    parser.add_argument("--patch-len", type=int, default=4)
    parser.add_argument("--emb-dim", type=int, default=64)
    parser.add_argument("--factor-dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--mask-ratio", type=float, default=0.3)
    parser.add_argument("--ema-tau", type=float, default=0.99)
    parser.add_argument("--curvature", type=float, default=1.0)
    parser.add_argument("--lambda-loc", type=float, default=1.0)
    parser.add_argument("--lambda-sea", type=float, default=1.0)
    parser.add_argument("--lambda-pop", type=float, default=1.0)
    parser.add_argument("--lambda-dis", type=float, default=0.1)
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    # window_len must be divisible by patch_len so that each window can be
    # reshaped into an integer number of patches of length patch_len.
    if args.window_len % args.patch_len != 0:
        raise SystemExit("window-len must be divisible by patch-len.")

    print(f"Loading SKAB-style CSV from {args.skab_path} ...")
    profiles, labels = build_windows_from_skab(
        csv_path=args.skab_path,
        time_col=args.time_col,
        feature_col=args.feature_col,
        label_col=args.label_col,
        window_len=args.window_len,
        stride=args.stride,
        sep=args.sep,
    )
    print(f"Total windows: {len(profiles)}, positives={labels.sum()}, negatives={(labels == 0).sum()}")

    profiles_norm, mean, std = normalize_profiles(profiles)
    print(f"Global normalization: mean={mean:.4f}, std={std:.4f}")

    dataset = PatchedProfilesDataset(profiles_norm, patch_len=args.patch_len)
    if len(dataset) != len(labels):
        raise RuntimeError(
            "Mismatch between number of windows and dataset entries; "
            "check window_len and patch_len."
        )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Training HyFactor-JEPA v2 on windowed data ...")
    model, train_set, val_set = train_hyfactor_jepa_v2(
        dataset=dataset,
        d_model=args.emb_dim,
        factor_dim=args.factor_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        train_fraction=args.train_fraction,
        device=device,
        mask_ratio=args.mask_ratio,
        ema_tau=args.ema_tau,
        curvature=args.curvature,
        lambda_loc=args.lambda_loc,
        lambda_sea=args.lambda_sea,
        lambda_pop=args.lambda_pop,
        lambda_dis=args.lambda_dis,
        sequential_split=True,
    )

    train_indices = np.array(list(train_set.indices), dtype=np.int64)
    val_indices = np.array(list(val_set.indices), dtype=np.int64)
    print(f"Train windows: {len(train_indices)}, validation windows: {len(val_indices)}")

    y_val = labels[val_indices]
    if len(np.unique(y_val)) < 2:
        print("Warning: validation labels contain a single class; ROC/AUC may be undefined.")

    # 1) HyFactor-JEPA v2 combined factor error on validation
    print("\n[1] HyFactor-JEPA v2 scores on validation windows")
    errors = compute_hyfactor_v2_errors_per_day(
        model=model,
        dataset=dataset,
        indices=val_indices.tolist(),
        device=device,
        batch_size=args.batch_size,
    )
    loc_errs = np.array([e[0] for e in errors], dtype=np.float32)
    sea_errs = np.array([e[1] for e in errors], dtype=np.float32)
    pop_errs = np.array([e[2] for e in errors], dtype=np.float32)

    eps = 1e-6
    loc_z = (loc_errs - loc_errs.mean()) / (loc_errs.std() + eps)
    sea_z = (sea_errs - sea_errs.mean()) / (sea_errs.std() + eps)
    pop_z = (pop_errs - pop_errs.mean()) / (pop_errs.std() + eps)
    hyfactor_scores = (loc_z + sea_z + pop_z) / 3.0

    def _safe_scores(name: str, scores: np.ndarray, y_true: np.ndarray) -> None:
        try:
            roc = roc_auc_score(y_true, scores)
            ap = average_precision_score(y_true, scores)
            print(f"{name}: ROC-AUC={roc:.4f}, AP={ap:.4f}")
        except ValueError as e:
            print(f"{name}: could not compute metrics ({e})")

    _safe_scores("HyFactor combined", hyfactor_scores, y_val)

    # 2) LOF / IF on raw window vectors
    print("\n[2] LOF / IF on raw window vectors")
    patches_np = dataset.patches.numpy()  # (N, n_patches, P)
    X_all = patches_np.reshape(patches_np.shape[0], -1)
    X_train = X_all[train_indices]
    X_val = X_all[val_indices]

    raw_lof_scores, raw_iso_scores = run_lof_if_on_features(X_train, X_val)
    _safe_scores("LOF raw", raw_lof_scores, y_val)
    _safe_scores("IF raw", raw_iso_scores, y_val)

    # 3) LOF / IF on HyFactor factor features
    print("\n[3] LOF / IF on HyFactor factor features")
    feats_train = compute_hyfactor_features(
        model=model,
        dataset=dataset,
        indices=train_indices.tolist(),
        device=device,
        batch_size=args.batch_size,
    )
    feats_val = compute_hyfactor_features(
        model=model,
        dataset=dataset,
        indices=val_indices.tolist(),
        device=device,
        batch_size=args.batch_size,
    )

    feat_lof_scores, feat_iso_scores = run_lof_if_on_features(feats_train, feats_val)
    _safe_scores("LOF HyFactor features", feat_lof_scores, y_val)
    _safe_scores("IF HyFactor features", feat_iso_scores, y_val)


if __name__ == "__main__":
    main()
