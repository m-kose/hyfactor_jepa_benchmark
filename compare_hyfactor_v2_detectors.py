"""
Compare HyFactor-JEPA v2 against LOF / Isolation Forest baselines.

This script:

- loads and normalizes LCL smart-meter daily profiles (same pipeline as
  ``jepa_smartmeter.py``),
- builds the patch-level dataset used by HyFactor-JEPA,
- trains HyFactor-JEPA v2 (from ``hyfactor_jepa_smartmeter_v2.py``),
- evaluates three families of anomaly scores on a validation split:

  1. LOF / Isolation Forest on raw normalized daily profiles (48-D),
  2. LOF / Isolation Forest on HyFactor-JEPA v2 factor features
     (day-level concatenation of local / seasonal / population latents),
  3. HyFactor-JEPA v2 alone: combined z-scored factor errors
     (local, seasonal, population).

It then prints score statistics, top-k anomaly lists for each detector,
and simple overlap counts between the detectors' top-k sets.

Example:

  python compare_hyfactor_v2_detectors.py \\
    --data-dir lcl_data \\
    --n-households 10 \\
    --max-days-per-household 150 \\
    --patch-len 4 \\
    --epochs 5 \\
    --batch-size 32 \\
    --top-k 10
"""

from __future__ import annotations

import argparse
from typing import Dict, Iterable, List, Sequence, Tuple

import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from jepa_smartmeter import (  # type: ignore[import]
    load_daily_profiles,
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

try:
    import matplotlib.pyplot as plt  # type: ignore[import]
except ImportError:  # pragma: no cover - optional dependency
    plt = None


def compute_hyfactor_features_per_day(
    model: HyFactorJEPAv2,
    dataset: PatchedProfilesDataset,
    indices: Sequence[int],
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    """
    Compute day-level HyFactor-JEPA v2 features for the given dataset indices.

    For each day, this builds a feature vector:

        [mean_patches(z_loc), mean_patches(log(z_sea)), mean_patches(log(z_pop))]

    where:
      - z_loc is the local Euclidean factor,
      - z_sea is the seasonal hyperbolic factor (mapped to tangent space),
      - z_pop is the population hyperbolic factor (mapped to tangent space).
    """
    model.eval()
    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    all_features: List[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            patches, meter_idx, dow, month, is_weekend = batch
            patches = patches.to(device)
            meter_idx = meter_idx.to(device)
            dow = dow.to(device)
            month = month.to(device)
            is_weekend = is_weekend.to(device)

            # Full (unmasked) encoder outputs
            b_full = model.online_encoder(
                patches, meter_idx, dow, month, is_weekend, mask=None
            )
            u = model.target_encoder(
                patches, meter_idx, dow, month, is_weekend, mask=None
            )

            # Local factor (Euclidean) from full context
            z_loc = model.loc_proj_ctx(b_full)  # (B, N, Df)

            # Seasonal / population hyperbolic factors
            z_sea_ctx, _, _ = model._seasonal_branch(b_full, u, meter_idx)
            z_pop_ctx, _, _ = model._population_branch(
                b_full, u, meter_idx, dow, is_weekend
            )

            # Map hyperbolic latents to tangent space for Euclidean LOF/IF
            q_sea = logmap0(z_sea_ctx, model.curvature)  # (B, N, Df)
            q_pop = logmap0(z_pop_ctx, model.curvature)  # (B, N, Df)

            # Aggregate per day by averaging over patches
            loc_day = z_loc.mean(dim=1)  # (B, Df)
            sea_day = q_sea.mean(dim=1)  # (B, Df)
            pop_day = q_pop.mean(dim=1)  # (B, Df)

            feats = torch.cat([loc_day, sea_day, pop_day], dim=-1)  # (B, 3*Df)
            all_features.append(feats.cpu().numpy())

    return np.concatenate(all_features, axis=0)


def run_lof_if_on_features(
    train_features: np.ndarray,
    val_features: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit LOF and IsolationForest on train_features and score val_features.
    """
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import LocalOutlierFactor
    except ImportError:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "scikit-learn is required for LOF / IsolationForest baselines "
            "but is not installed."
        )

    lof = LocalOutlierFactor(
        n_neighbors=20,
        novelty=True,
    )
    lof.fit(train_features)
    lof_scores = -lof.score_samples(val_features)

    iso = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=0,
    )
    iso.fit(train_features)
    iso_scores = -iso.score_samples(val_features)

    return lof_scores, iso_scores


def summarize_scores(name: str, scores: np.ndarray) -> None:
    """
    Print basic statistics for a 1D array of anomaly scores.
    """
    stats = (
        float(scores.mean()),
        float(scores.std()),
        float(scores.min()),
        float(scores.max()),
    )
    print(
        f"{name}: mean={stats[0]:.4f}, std={stats[1]:.4f}, "
        f"min={stats[2]:.4f}, max={stats[3]:.4f}"
    )


def build_topk_entries(
    scores: np.ndarray,
    val_indices: Sequence[int],
    dataset: PatchedProfilesDataset,
    top_k: int,
) -> List[Tuple[float, str, object, int]]:
    """
    Build sorted (score, meter_id, date, idx) entries for validation samples.
    """
    order = np.argsort(scores)[::-1]
    k = min(top_k, len(order))
    entries: List[Tuple[float, str, object, int]] = []
    for rank_idx in order[:k]:
        idx = val_indices[rank_idx]
        meta = dataset.meta[idx]
        # Normalize date type to ``datetime.date`` to make overlap comparisons
        # robust to pandas Timestamp vs date differences.
        meter_id = meta.meter_id
        date = getattr(meta.date, "date", lambda: meta.date)()
        entries.append((float(scores[rank_idx]), meter_id, date, idx))
    return entries


def overlap_count(
    a: Iterable[Tuple[str, object]],
    b: Iterable[Tuple[str, object]],
) -> int:
    """
    Count overlap between two sets of (meter_id, date) pairs.
    """
    set_a = set(a)
    set_b = set(b)
    return len(set_a & set_b)


def plot_top_profiles(
    dataset: PatchedProfilesDataset,
    entries: List[Tuple[float, str, object, int]],
    train_indices: Sequence[int],
    title: str,
    filename: str,
    max_cases: int = 5,
) -> None:
    """
    Plot daily curves for the top entries of one detector and save to PNG.

    Each subplot shows the full normalized daily load profile reconstructed
    from patches for one (meter_id, date) pair.
    """
    if plt is None or not entries:
        return

    k = min(max_cases, len(entries))
    if k == 0:
        return

    os.makedirs("figures", exist_ok=True)

    fig, axes = plt.subplots(k, 1, figsize=(9, 2.5 * k), sharex=True)
    if k == 1:
        axes = [axes]

    total_steps = dataset.patches.shape[1] * dataset.patch_len
    hours = np.arange(total_steps) * 0.5  # 48 half-hours -> 24 h (for patch_len=4)

    def _is_weekend(d: object) -> bool:
        # ``date`` can be a ``datetime.date`` or pandas Timestamp; both have ``weekday()``.
        if hasattr(d, "weekday"):
            return bool(d.weekday() >= 5)
        return False

    for ax, (_, meter_id, date, idx) in zip(axes, entries[:k]):
        day_patches = dataset.patches[idx].cpu().numpy()  # (N_patches, P)
        vals = day_patches.reshape(-1)  # (T,)
        ax.plot(hours, vals, marker="o", label="day")

        # Compute a simple "normal" reference: mean profile over training days
        # of the same meter and same weekend/weekday type (if available).
        target_weekend = _is_weekend(date)
        ref_idxs_meter = [
            i
            for i in train_indices
            if dataset.meta[i].meter_id == meter_id
        ]
        ref_idxs = [
            i
            for i in ref_idxs_meter
            if _is_weekend(dataset.meta[i].date) == target_weekend
        ]
        if not ref_idxs:
            ref_idxs = ref_idxs_meter
        if not ref_idxs:
            # Fallback: all training days
            ref_idxs = list(train_indices)

        ref_patches = dataset.patches[ref_idxs].cpu().numpy()  # (R, N_patches, P)
        ref_flat = ref_patches.reshape(ref_patches.shape[0], -1)  # (R, T)
        ref_vals = ref_flat.mean(axis=0)
        ref_std = ref_flat.std(axis=0) + 1e-6

        # Per-time-step z-scores and a simple aggregate deviation metric.
        z = (vals - ref_vals) / ref_std
        mean_abs_z = float(np.mean(np.abs(z)))

        ax.plot(hours, ref_vals, color="tab:orange", linestyle="--", label="avg")

        ax.set_ylabel("norm. kWh/hh")
        ax.set_title(f"{meter_id} {date} (mean |z|={mean_abs_z:.2f})")
        ax.legend(fontsize=8)

    axes[-1].set_xlabel("Hours since midnight")
    fig.suptitle(title)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path = os.path.join("figures", filename)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare HyFactor-JEPA v2 anomaly scores with LOF/IF baselines "
            "on raw daily profiles and HyFactor factor features."
        )
    )
    parser.add_argument("--data-dir", type=str, default="lcl_data")
    parser.add_argument("--n-households", type=int, default=10)
    parser.add_argument("--max-days-per-household", type=int, default=60)
    parser.add_argument("--patch-len", type=int, default=4)
    parser.add_argument("--emb-dim", type=int, default=64, help="Base d_model.")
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
    parser.add_argument("--top-k", type=int, default=10)

    args = parser.parse_args()

    print("Loading daily profiles ...")
    profiles = load_daily_profiles(
        data_dir=args.data_dir,
        n_households=args.n_households,
        max_days_per_household=args.max_days_per_household,
    )
    profiles, mean, std = normalize_profiles(profiles)
    print(
        f"Loaded {len(profiles)} normalized daily profiles "
        f"(global mean={mean:.4f}, std={std:.4f})."
    )

    dataset = PatchedProfilesDataset(profiles, patch_len=args.patch_len)
    print(
        f"PatchedProfilesDataset: {len(dataset)} days, "
        f"{dataset.n_patches} patches per day, patch_len={dataset.patch_len}, "
        f"{dataset.num_meters} meters."
    )

    model, train_set, val_set = train_hyfactor_jepa_v2(
        dataset=dataset,
        d_model=args.emb_dim,
        factor_dim=args.factor_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        train_fraction=args.train_fraction,
        device=args.device,
        mask_ratio=args.mask_ratio,
        ema_tau=args.ema_tau,
        curvature=args.curvature,
        lambda_loc=args.lambda_loc,
        lambda_sea=args.lambda_sea,
        lambda_pop=args.lambda_pop,
        lambda_dis=args.lambda_dis,
    )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    train_indices = list(train_set.indices)
    val_indices = list(val_set.indices)
    print(f"\nTrain days: {len(train_indices)}, validation days: {len(val_indices)}")

    # 1) HyFactor-JEPA v2 factor error scores on validation set
    print("\n[1] HyFactor-JEPA v2 factor errors on validation set")
    errors = compute_hyfactor_v2_errors_per_day(
        model=model,
        dataset=dataset,
        indices=val_indices,
        device=device,
        batch_size=args.batch_size,
    )
    loc_errs = np.array([e[0] for e in errors], dtype=np.float32)
    sea_errs = np.array([e[1] for e in errors], dtype=np.float32)
    pop_errs = np.array([e[2] for e in errors], dtype=np.float32)

    summarize_scores("HyFactor local error", loc_errs)
    summarize_scores("HyFactor seasonal error", sea_errs)
    summarize_scores("HyFactor population error", pop_errs)

    eps = 1e-6
    loc_z = (loc_errs - loc_errs.mean()) / (loc_errs.std() + eps)
    sea_z = (sea_errs - sea_errs.mean()) / (sea_errs.std() + eps)
    pop_z = (pop_errs - pop_errs.mean()) / (pop_errs.std() + eps)
    hyfactor_combined = (loc_z + sea_z + pop_z) / 3.0
    summarize_scores("HyFactor combined score", hyfactor_combined)

    # Build HyFactor top-k entries
    k = min(args.top_k, len(hyfactor_combined))
    order_hy = np.argsort(hyfactor_combined)[::-1]
    hyfactor_top: List[Tuple[float, str, object, int]] = []
    for rank_idx in order_hy[:k]:
        # errors list is in the same order as val_indices
        meter_id = errors[rank_idx][3]
        date = errors[rank_idx][4]
        idx = val_indices[rank_idx]
        hyfactor_top.append((float(hyfactor_combined[rank_idx]), meter_id, date, idx))

    print(f"\nTop {k} validation days by HyFactor-JEPA v2 combined score:")
    for rank, (score, meter_id, date, _) in enumerate(hyfactor_top, start=1):
        print(f"  {rank}. meter={meter_id}, date={date}, score={score:.4f}")

    # 2) LOF / IsolationForest on raw normalized daily profiles
    print("\n[2] LOF / IsolationForest on raw normalized daily profiles")
    # Reconstruct raw day vectors from patches
    patches_np = dataset.patches.numpy()  # (N_days, N_patches, P)
    X_all = patches_np.reshape(patches_np.shape[0], -1)
    X_train = X_all[train_indices]
    X_val = X_all[val_indices]

    try:
        raw_lof_scores, raw_iso_scores = run_lof_if_on_features(X_train, X_val)
    except RuntimeError as e:
        print(str(e))
        return

    summarize_scores("LOF raw profiles", raw_lof_scores)
    summarize_scores("IF raw profiles", raw_iso_scores)

    raw_lof_top = build_topk_entries(
        raw_lof_scores, val_indices, dataset, top_k=args.top_k
    )
    raw_iso_top = build_topk_entries(
        raw_iso_scores, val_indices, dataset, top_k=args.top_k
    )

    print(f"\nTop {k} validation days by LOF (raw profiles):")
    for rank, (score, meter_id, date, _) in enumerate(raw_lof_top, start=1):
        print(f"  {rank}. meter={meter_id}, date={date}, score={score:.4f}")

    print(f"\nTop {k} validation days by IsolationForest (raw profiles):")
    for rank, (score, meter_id, date, _) in enumerate(raw_iso_top, start=1):
        print(f"  {rank}. meter={meter_id}, date={date}, score={score:.4f}")

    # 3) LOF / IsolationForest on HyFactor factor features
    print("\n[3] LOF / IsolationForest on HyFactor-JEPA v2 factor features")
    features_all = compute_hyfactor_features_per_day(
        model=model,
        dataset=dataset,
        indices=list(range(len(dataset))),
        device=device,
        batch_size=args.batch_size,
    )
    feat_train = features_all[train_indices]
    feat_val = features_all[val_indices]

    feat_lof_scores, feat_iso_scores = run_lof_if_on_features(feat_train, feat_val)

    summarize_scores("LOF HyFactor features", feat_lof_scores)
    summarize_scores("IF HyFactor features", feat_iso_scores)

    feat_lof_top = build_topk_entries(
        feat_lof_scores, val_indices, dataset, top_k=args.top_k
    )
    feat_iso_top = build_topk_entries(
        feat_iso_scores, val_indices, dataset, top_k=args.top_k
    )

    print(f"\nTop {k} validation days by LOF (HyFactor features):")
    for rank, (score, meter_id, date, _) in enumerate(feat_lof_top, start=1):
        print(f"  {rank}. meter={meter_id}, date={date}, score={score:.4f}")

    print(f"\nTop {k} validation days by IsolationForest (HyFactor features):")
    for rank, (score, meter_id, date, _) in enumerate(feat_iso_top, start=1):
        print(f"  {rank}. meter={meter_id}, date={date}, score={score:.4f}")

    # 4) Simple overlap comparison between top-k sets
    print(f"\n[4] Top-{k} overlap between detectors (by (meter_id, date))")

    def pair_key_list(entries: List[Tuple[float, str, object, int]]) -> List[Tuple[str, object]]:
        # Convert all dates to plain ``datetime.date`` for consistent equality.
        keys: List[Tuple[str, object]] = []
        for _, m, d, _ in entries:
            if hasattr(d, "date"):
                d_key = d.date()
            else:
                d_key = d
            keys.append((m, d_key))
        return keys

    hy_keys = pair_key_list(hyfactor_top)
    raw_lof_keys = pair_key_list(raw_lof_top)
    raw_iso_keys = pair_key_list(raw_iso_top)
    feat_lof_keys = pair_key_list(feat_lof_top)
    feat_iso_keys = pair_key_list(feat_iso_top)

    detectors = {
        "HyFactor": hy_keys,
        "LOF raw": raw_lof_keys,
        "IF raw": raw_iso_keys,
        "LOF HyFactor": feat_lof_keys,
        "IF HyFactor": feat_iso_keys,
    }

    names = list(detectors.keys())
    for i, name_i in enumerate(names):
        for j, name_j in enumerate(names):
            if j <= i:
                continue
            ov = overlap_count(detectors[name_i], detectors[name_j])
            print(
                f"  Overlap(H@{k}, {name_i} vs {name_j}) = {ov} "
                f"({ov}/{k} shared top-k days)"
            )

    # 5) Visualize daily curves for top anomalies of each detector
    if plt is None:
        print(
            "\nmatplotlib is not installed; skipping daily-profile visualizations."
        )
        return

    print(
        "\n[5] Saving daily-profile plots for top anomalies of each detector to 'figures/'."
    )
    plot_top_profiles(
        dataset,
        hyfactor_top,
        train_indices,
        title="HyFactor-JEPA v2 combined score: top validation days",
        filename="hyfactor_v2_top_profiles.png",
        max_cases=min(5, k),
    )
    plot_top_profiles(
        dataset,
        raw_lof_top,
        train_indices,
        title="LOF (raw profiles): top validation days",
        filename="lof_raw_top_profiles.png",
        max_cases=min(5, k),
    )
    plot_top_profiles(
        dataset,
        raw_iso_top,
        train_indices,
        title="IsolationForest (raw profiles): top validation days",
        filename="if_raw_top_profiles.png",
        max_cases=min(5, k),
    )
    plot_top_profiles(
        dataset,
        feat_lof_top,
        train_indices,
        title="LOF (HyFactor features): top validation days",
        filename="lof_hyfactor_features_top_profiles.png",
        max_cases=min(5, k),
    )
    plot_top_profiles(
        dataset,
        feat_iso_top,
        train_indices,
        title="IsolationForest (HyFactor features): top validation days",
        filename="if_hyfactor_features_top_profiles.png",
        max_cases=min(5, k),
    )


if __name__ == "__main__":
    main()
