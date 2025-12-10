"""
Batch evaluation of HyFactor-JEPA v2 and LOF/IF across multiple SKAB files.

This script loops over a set of SKAB CSV files (for example, all series
under ``SKAB/data/valve1/*.csv`` and ``SKAB/data/valve2/*.csv``), runs the
windowed HyFactor-JEPA v2 experiment on each file, and reports per-file and
macro-averaged ROC-AUC / Average Precision for:

- HyFactor-JEPA v2 combined factor error,
- LOF / Isolation Forest on raw window vectors,
- LOF / Isolation Forest on HyFactor factor features.
"""

from __future__ import annotations

import argparse
import glob
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from factorized_jepa_smartmeter import PatchedProfilesDataset  # type: ignore[import]
from hyfactor_jepa_smartmeter_v2 import (  # type: ignore[import]
    compute_hyfactor_v2_errors_per_day,
    train_hyfactor_jepa_v2,
)
from jepa_smartmeter import DailyProfile, normalize_profiles  # type: ignore[import]
from skab_hyfactor_experiment import (  # type: ignore[import]
    build_windows_from_skab,
    compute_hyfactor_features,
    run_lof_if_on_features,
)


def evaluate_on_file(
    path: str,
    args: argparse.Namespace,
) -> Dict[str, float]:
    """
    Run the HyFactor-JEPA v2 + LOF/IF evaluation on a single SKAB CSV file.
    """
    print(f"\n=== Evaluating {path} ===")
    profiles, labels = build_windows_from_skab(
        csv_path=path,
        time_col=args.time_col,
        feature_col=args.feature_col,
        label_col=args.label_col,
        window_len=args.window_len,
        stride=args.stride,
        sep=args.sep,
    )
    if len(np.unique(labels)) < 2:
        print("  [skip] Only one class present in labels; skipping file.")
        return {}

    profiles_norm, mean, std = normalize_profiles(profiles)
    print(
        f"  Windows={len(profiles_norm)}, positives={labels.sum()}, "
        f"negatives={(labels == 0).sum()}, norm mean={mean:.4f}, std={std:.4f}"
    )

    dataset = PatchedProfilesDataset(profiles_norm, patch_len=args.patch_len)
    if len(dataset) != len(labels):
        print("  [skip] Dataset length mismatch; skipping file.")
        return {}

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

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
    y_val = labels[val_indices]
    if len(np.unique(y_val)) < 2:
        print("  [skip] Validation split has a single class; skipping metrics.")
        return {}

    def _safe_scores(name: str, scores: np.ndarray) -> Tuple[float, float]:
        try:
            roc = roc_auc_score(y_val, scores)
            ap = average_precision_score(y_val, scores)
            print(f"  {name}: ROC-AUC={roc:.4f}, AP={ap:.4f}")
            return float(roc), float(ap)
        except ValueError as e:
            print(f"  {name}: could not compute metrics ({e})")
            return float("nan"), float("nan")

    metrics: Dict[str, float] = {}

    # 1) HyFactor combined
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
    hy_scores = (loc_z + sea_z + pop_z) / 3.0
    roc, ap = _safe_scores("HyFactor combined", hy_scores)
    metrics["hyfactor_roc"] = roc
    metrics["hyfactor_ap"] = ap

    # 2) LOF / IF on raw windows
    patches_np = dataset.patches.numpy()
    X_all = patches_np.reshape(patches_np.shape[0], -1)
    X_train = X_all[train_indices]
    X_val = X_all[val_indices]
    lof_raw, if_raw = run_lof_if_on_features(X_train, X_val)
    roc, ap = _safe_scores("LOF raw", lof_raw)
    metrics["lof_raw_roc"] = roc
    metrics["lof_raw_ap"] = ap
    roc, ap = _safe_scores("IF raw", if_raw)
    metrics["if_raw_roc"] = roc
    metrics["if_raw_ap"] = ap

    # 3) LOF / IF on HyFactor features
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
    lof_feat, if_feat = run_lof_if_on_features(feats_train, feats_val)
    roc, ap = _safe_scores("LOF HyFactor features", lof_feat)
    metrics["lof_feat_roc"] = roc
    metrics["lof_feat_ap"] = ap
    roc, ap = _safe_scores("IF HyFactor features", if_feat)
    metrics["if_feat_roc"] = roc
    metrics["if_feat_ap"] = ap

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run HyFactor-JEPA v2 and LOF/IF across multiple SKAB CSV files "
            "and report macro-averaged ROC-AUC / AP."
        )
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="SKAB/data/valve*/[0-9]*.csv",
        help="Glob pattern for SKAB CSV files.",
    )
    parser.add_argument("--time-col", type=str, default="datetime")
    parser.add_argument("--feature-col", type=str, default="Volume Flow RateRMS")
    parser.add_argument("--label-col", type=str, default="anomaly")
    parser.add_argument("--sep", type=str, default=";")
    parser.add_argument("--window-len", type=int, default=48)
    parser.add_argument(
        "--stride",
        type=int,
        default=48,
        help="Stride between windows (default non-overlapping).",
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

    if args.window_len % args.patch_len != 0:
        raise SystemExit("window-len must be divisible by patch-len.")

    file_paths = sorted(glob.glob(args.glob))
    if not file_paths:
        raise SystemExit(f"No SKAB files matched glob: {args.glob}")

    all_metrics: Dict[str, List[float]] = {}

    for path in file_paths:
        m = evaluate_on_file(path, args)
        for key, val in m.items():
            if np.isnan(val):
                continue
            all_metrics.setdefault(key, []).append(val)

    if not all_metrics:
        print("\nNo valid metrics collected (all files were skipped).")
        return

    print("\n=== Macro-averaged metrics across files ===")
    for key, vals in sorted(all_metrics.items()):
        arr = np.array(vals, dtype=np.float32)
        mean = float(arr.mean())
        std = float(arr.std())
        print(f"{key}: mean={mean:.4f}, std={std:.4f}, n_files={len(arr)}")


if __name__ == "__main__":
    main()

