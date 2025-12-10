"""
HyFactor-JEPA v2 (refined seasonal & population context) on smart-meter data.

This file is a copy of ``hyfactor_jepa_smartmeter.py`` with two main
changes suggested by the model critique:

- Seasonal branch:
  - still aggregates per meter in hyperbolic space, but
  - excludes the *current* day from the per-meter mean when possible
    (so context ≈ "other days of this meter" instead of including self).

- Population branch:
  - builds per-sample population context from *other* meters in the batch,
  - prefers peers with the same weekend flag, and always excludes the
    current sample itself; if no such peers exist, falls back to broader
    neighbours (other meters, then everyone except self).

The rest of the pipeline (dataset, encoders, loss weights, scoring) is
unchanged from the original HyFactor-JEPA implementation.
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split

from jepa_smartmeter import (  # type: ignore[import]
    load_daily_profiles,
    normalize_profiles,
)
from factorized_jepa_smartmeter import (  # type: ignore[import]
    PatchedProfilesDataset,
    PatchTransformerEncoder,
    PatchedSampleMeta,
    ema_update,
    cross_covariance,
)


def project_to_poincare_ball(x: torch.Tensor, c: float, eps: float = 1e-5) -> torch.Tensor:
    """
    Project x onto the open Poincaré ball of curvature c>0 (radius 1/sqrt(c)).
    """
    if c <= 0:
        raise ValueError("Curvature c must be positive for Poincaré ball.")
    sqrt_c = c ** 0.5
    norm = torch.norm(x, dim=-1, keepdim=True)
    max_norm = (1.0 - eps) / sqrt_c
    scale = max_norm / norm.clamp_min(1e-15)
    mask = norm > max_norm
    x_proj = torch.where(mask, x * scale, x)
    return x_proj


def expmap0(v: torch.Tensor, c: float) -> torch.Tensor:
    """
    Exponential map at the origin for the Poincaré ball with curvature c>0.
    """
    if c <= 0:
        raise ValueError("Curvature c must be positive.")
    sqrt_c = c ** 0.5
    norm_v = torch.norm(v, dim=-1, keepdim=True).clamp_min(1e-15)
    factor = torch.tanh(sqrt_c * norm_v) / (sqrt_c * norm_v)
    x = factor * v
    return project_to_poincare_ball(x, c)


def logmap0(x: torch.Tensor, c: float) -> torch.Tensor:
    """
    Logarithmic map at the origin for the Poincaré ball with curvature c>0.
    """
    if c <= 0:
        raise ValueError("Curvature c must be positive.")
    sqrt_c = c ** 0.5
    norm_x = torch.norm(x, dim=-1, keepdim=True).clamp_min(1e-15)
    arg = (sqrt_c * norm_x).clamp(max=1.0 - 1e-5)
    factor = (1.0 / sqrt_c) * torch.atanh(arg) / norm_x
    v = factor * x
    return v


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: float) -> torch.Tensor:
    """
    Möbius addition on the Poincaré ball of curvature c>0.
    """
    if c <= 0:
        raise ValueError("Curvature c must be positive.")
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = 1 + 2 * c * xy + (c ** 2) * x2 * y2
    return project_to_poincare_ball(num / denom.clamp_min(1e-15), c)


def poincare_distance(x: torch.Tensor, y: torch.Tensor, c: float) -> torch.Tensor:
    """
    Geodesic distance on the Poincaré ball of curvature c>0.

    Returns distance with shape broadcast over the last dimension
    (i.e. x,y shape (..., D) -> (...)).
    """
    if c <= 0:
        raise ValueError("Curvature c must be positive.")
    sqrt_c = c ** 0.5
    diff = mobius_add(-x, y, c)
    norm = torch.norm(diff, dim=-1, keepdim=True).clamp_min(1e-15)
    arg = (sqrt_c * norm).clamp(max=1.0 - 1e-5)
    dist = 2.0 / sqrt_c * torch.atanh(arg)
    return dist.squeeze(-1)


class HyFactorJEPAv2(nn.Module):
    """
    HyFactor-JEPA v2:
      - Euclidean local factor (masked-patch JEPA),
      - hyperbolic seasonal and population factors with refined context.
    """

    def __init__(
        self,
        patch_len: int,
        n_patches: int,
        num_meters: int,
        d_model: int = 64,
        factor_dim: int = 32,
        mask_ratio: float = 0.3,
        ema_tau: float = 0.99,
        curvature: float = 1.0,
        lambda_loc: float = 1.0,
        lambda_sea: float = 1.0,
        lambda_pop: float = 1.0,
        lambda_dis: float = 0.1,
    ):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.ema_tau = ema_tau
        self.curvature = curvature
        self.lambda_loc = lambda_loc
        self.lambda_sea = lambda_sea
        self.lambda_pop = lambda_pop
        self.lambda_dis = lambda_dis

        self.online_encoder = PatchTransformerEncoder(
            patch_len=patch_len,
            n_patches=n_patches,
            num_meters=num_meters,
            d_model=d_model,
        )
        self.target_encoder = PatchTransformerEncoder(
            patch_len=patch_len,
            n_patches=n_patches,
            num_meters=num_meters,
            d_model=d_model,
        )
        self.target_encoder.load_state_dict(self.online_encoder.state_dict())
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # Local Euclidean branch
        self.loc_proj_ctx = torch.nn.Linear(d_model, factor_dim)
        self.loc_proj_tgt = torch.nn.Linear(d_model, factor_dim)
        self.loc_predictor = torch.nn.Sequential(
            torch.nn.Linear(factor_dim, factor_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(factor_dim, factor_dim),
        )

        # Seasonal hyperbolic branch
        self.sea_proj_ctx = torch.nn.Linear(d_model, factor_dim)
        self.sea_proj_tgt = torch.nn.Linear(d_model, factor_dim)
        self.sea_predictor = torch.nn.Sequential(
            torch.nn.Linear(factor_dim, factor_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(factor_dim, factor_dim),
        )

        # Population hyperbolic branch
        self.pop_proj_ctx = torch.nn.Linear(d_model, factor_dim)
        self.pop_proj_tgt = torch.nn.Linear(d_model, factor_dim)
        self.pop_predictor = torch.nn.Sequential(
            torch.nn.Linear(factor_dim, factor_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(factor_dim, factor_dim),
        )

    def _sample_mask(self, batch_size: int, n_patches: int, device: torch.device) -> torch.Tensor:
        num_mask = max(1, int(n_patches * self.mask_ratio))
        mask = torch.zeros(batch_size, n_patches, dtype=torch.bool, device=device)
        for b in range(batch_size):
            idx = torch.randperm(n_patches, device=device)[:num_mask]
            mask[b, idx] = True
        return mask

    def forward(
        self,
        patches: torch.Tensor,
        meter_idx: torch.Tensor,
        dow: torch.Tensor,
        month: torch.Tensor,
        is_weekend: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass returning total loss and per-branch components.
        """
        device = patches.device
        bsz, n_patches, _ = patches.shape
        mask = self._sample_mask(bsz, n_patches, device)

        # Encoders
        b_ctx = self.online_encoder(
            patches, meter_idx, dow, month, is_weekend, mask=mask
        )
        b_full = self.online_encoder(
            patches, meter_idx, dow, month, is_weekend, mask=None
        )
        with torch.no_grad():
            u = self.target_encoder(
                patches, meter_idx, dow, month, is_weekend, mask=None
            )

        # Local branch (Euclidean) ----------------------------------------
        z_loc = self.loc_proj_ctx(b_ctx)
        t_loc = self.loc_proj_tgt(u)
        pred_loc = self.loc_predictor(z_loc)

        loc_diff = torch.abs(pred_loc - t_loc)
        if mask.any():
            loc_loss = loc_diff[mask].mean()
        else:
            loc_loss = loc_diff.mean()

        # Seasonal hyperbolic branch --------------------------------------
        z_sea_ctx, t_sea, pred_sea = self._seasonal_branch(
            b_full, u, meter_idx
        )
        sea_dist = poincare_distance(pred_sea, t_sea, self.curvature)
        sea_loss = sea_dist.mean()

        # Population hyperbolic branch ------------------------------------
        z_pop_ctx, t_pop, pred_pop = self._population_branch(
            b_full, u, meter_idx, dow, is_weekend
        )
        pop_dist = poincare_distance(pred_pop, t_pop, self.curvature)
        pop_loss = pop_dist.mean()

        # Disentanglement in tangent space --------------------------------
        z_loc_flat = z_loc.reshape(-1, z_loc.shape[-1])
        z_sea_tan_flat = logmap0(z_sea_ctx, self.curvature).reshape(
            -1, z_sea_ctx.shape[-1]
        )
        z_pop_tan_flat = logmap0(z_pop_ctx, self.curvature).reshape(
            -1, z_pop_ctx.shape[-1]
        )

        cov_ls = cross_covariance(z_loc_flat, z_sea_tan_flat)
        cov_lp = cross_covariance(z_loc_flat, z_pop_tan_flat)
        cov_sp = cross_covariance(z_sea_tan_flat, z_pop_tan_flat)
        dis_loss = (cov_ls.pow(2).mean() + cov_lp.pow(2).mean() + cov_sp.pow(2).mean())

        total_loss = (
            self.lambda_loc * loc_loss
            + self.lambda_sea * sea_loss
            + self.lambda_pop * pop_loss
            + self.lambda_dis * dis_loss
        )

        return total_loss, {
            "L_loc": loc_loss.detach(),
            "L_sea": sea_loss.detach(),
            "L_pop": pop_loss.detach(),
            "L_dis": dis_loss.detach(),
        }

    def _seasonal_branch(
        self,
        b_full: torch.Tensor,
        u: torch.Tensor,
        meter_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Seasonal branch: hyperbolic context aggregated per meter in tangent space.

        Compared to the original implementation, this excludes the current
        day from the per-meter mean whenever possible, so each day's context
        is defined by "other days of the same meter" in the batch.
        """
        # Map encoder outputs to hyperbolic space
        v_ctx = self.sea_proj_ctx(b_full)
        v_tgt = self.sea_proj_tgt(u)
        h_ctx = expmap0(v_ctx, self.curvature)
        h_tgt = expmap0(v_tgt, self.curvature)

        # Tangent-space aggregation over same-meter days
        q_ctx = logmap0(h_ctx, self.curvature)  # (B, N, Df)
        z_ctx = torch.zeros_like(q_ctx)

        unique_meters = meter_idx.unique()
        for m in unique_meters:
            batch_mask = meter_idx == m  # (B,)
            idxs = batch_mask.nonzero(as_tuple=True)[0]
            if idxs.numel() == 0:
                continue
            group_q = q_ctx[idxs]  # (G, N, Df)
            G = group_q.shape[0]
            if G == 1:
                # Only one day of this meter in the batch; fall back to self.
                z_ctx[idxs[0]] = group_q[0]
            else:
                # For each day, mean over "other" days of the same meter.
                group_sum = group_q.sum(dim=0)  # (N, Df)
                for local_idx, b_idx in enumerate(idxs):
                    others_sum = group_sum - group_q[local_idx]
                    others_mean = others_sum / (G - 1)
                    z_ctx[b_idx] = others_mean

        # Predictor operates in tangent space, then exp-map back
        q_pred = self.sea_predictor(z_ctx)
        h_pred = expmap0(q_pred, self.curvature)
        z_latent = expmap0(z_ctx, self.curvature)
        return z_latent, h_tgt, h_pred

    def _population_branch(
        self,
        b_full: torch.Tensor,
        u: torch.Tensor,
        meter_idx: torch.Tensor,
        dow: torch.Tensor,
        is_weekend: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Population branch with per-sample context.

        For each day in the batch, builds a population context from:
          - "other meters" (excludes the current meter),
          - preferably with the same weekend flag,
          - always excludes the current sample itself.

        If no such peers exist, falls back to broader sets (other meters,
        then everyone except self).
        """
        v_ctx = self.pop_proj_ctx(b_full)
        v_tgt = self.pop_proj_tgt(u)
        h_ctx = expmap0(v_ctx, self.curvature)
        h_tgt = expmap0(v_tgt, self.curvature)

        q_ctx = logmap0(h_ctx, self.curvature)  # (B, N, Df)
        z_ctx = torch.zeros_like(q_ctx)

        bsz = q_ctx.shape[0]
        idx_range = torch.arange(bsz, device=q_ctx.device)

        for i in range(bsz):
            base_meter = meter_idx[i]
            base_weekend = is_weekend[i]
            base_dow = dow[i]

            # Prefer peers: different meter, same weekend flag and same DOW, not self.
            mask = (
                (idx_range != i)
                & (meter_idx != base_meter)
                & (is_weekend == base_weekend)
                & (dow == base_dow)
            )
            if not mask.any():
                # Fall back: different meter, same weekend flag.
                mask = (
                    (idx_range != i)
                    & (meter_idx != base_meter)
                    & (is_weekend == base_weekend)
                )
            if not mask.any():
                # Fall back: different meter, any calendar.
                mask = (idx_range != i) & (meter_idx != base_meter)
            if not mask.any():
                # Fall back: everyone except self.
                mask = idx_range != i
            if not mask.any():
                # Degenerate (batch size 1); fall back to self.
                peers = q_ctx[i : i + 1]
            else:
                peers = q_ctx[mask]

            mean_q = peers.mean(dim=0)  # (N, Df)
            z_ctx[i] = mean_q

        q_pred = self.pop_predictor(z_ctx)
        h_pred = expmap0(q_pred, self.curvature)
        z_latent = expmap0(z_ctx, self.curvature)
        return z_latent, h_tgt, h_pred


def train_hyfactor_jepa_v2(
    dataset: PatchedProfilesDataset,
    d_model: int = 64,
    factor_dim: int = 32,
    batch_size: int = 64,
    epochs: int = 5,
    lr: float = 1e-3,
    train_fraction: float = 0.8,
    device: str | None = None,
    mask_ratio: float = 0.3,
    ema_tau: float = 0.99,
    curvature: float = 1.0,
    lambda_loc: float = 1.0,
    lambda_sea: float = 1.0,
    lambda_pop: float = 1.0,
    lambda_dis: float = 0.1,
    sequential_split: bool = False,
) -> Tuple[HyFactorJEPAv2, torch.utils.data.Subset, torch.utils.data.Subset]:
    """
    Train HyFactor-JEPA v2 on patched daily profiles.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    n_total = len(dataset)
    n_train = max(1, int(n_total * train_fraction))
    n_val = max(1, n_total - n_train)
    if n_train + n_val > n_total:
        n_train = n_total - 1
        n_val = 1

    if sequential_split:
        indices = list(range(n_total))
        train_indices = indices[:n_train]
        val_indices = indices[n_train : n_train + n_val]
        train_set = Subset(dataset, train_indices)
        val_set = Subset(dataset, val_indices)
    else:
        train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, drop_last=False
    )

    model = HyFactorJEPAv2(
        patch_len=dataset.patch_len,
        n_patches=dataset.n_patches,
        num_meters=dataset.num_meters,
        d_model=d_model,
        factor_dim=factor_dim,
        mask_ratio=mask_ratio,
        ema_tau=ema_tau,
        curvature=curvature,
        lambda_loc=lambda_loc,
        lambda_sea=lambda_sea,
        lambda_pop=lambda_pop,
        lambda_dis=lambda_dis,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_stats = {"L_loc": 0.0, "L_sea": 0.0, "L_pop": 0.0, "L_dis": 0.0}
        n_batches = 0

        for batch in train_loader:
            patches, meter_idx, dow, month, is_weekend = batch
            patches = patches.to(device)
            meter_idx = meter_idx.to(device)
            dow = dow.to(device)
            month = month.to(device)
            is_weekend = is_weekend.to(device)

            loss, stats = model(patches, meter_idx, dow, month, is_weekend)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ema_update(model.target_encoder, model.online_encoder, model.ema_tau)

            train_loss += loss.item()
            for k in train_stats:
                train_stats[k] += float(stats[k])
            n_batches += 1

        avg_train_loss = train_loss / max(1, n_batches)
        avg_stats = {k: v / max(1, n_batches) for k, v in train_stats.items()}

        model.eval()
        val_loss = 0.0
        val_stats = {"L_loc": 0.0, "L_sea": 0.0, "L_pop": 0.0, "L_dis": 0.0}
        n_val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                patches, meter_idx, dow, month, is_weekend = batch
                patches = patches.to(device)
                meter_idx = meter_idx.to(device)
                dow = dow.to(device)
                month = month.to(device)
                is_weekend = is_weekend.to(device)

                loss, stats = model(patches, meter_idx, dow, month, is_weekend)
                val_loss += loss.item()
                for k in val_stats:
                    val_stats[k] += float(stats[k])
                n_val_batches += 1

        avg_val_loss = val_loss / max(1, n_val_batches)
        avg_val_stats = {k: v / max(1, n_val_batches) for k, v in val_stats.items()}

        print(
            f"Epoch {epoch}/{epochs} - "
            f"train loss={avg_train_loss:.4f} "
            f"(loc={avg_stats['L_loc']:.4f}, sea={avg_stats['L_sea']:.4f}, "
            f"pop={avg_stats['L_pop']:.4f}, dis={avg_stats['L_dis']:.4f}) - "
            f"val loss={avg_val_loss:.4f} "
            f"(loc={avg_val_stats['L_loc']:.4f}, sea={avg_val_stats['L_sea']:.4f}, "
            f"pop={avg_val_stats['L_pop']:.4f}, dis={avg_val_stats['L_dis']:.4f})"
        )

    return model, train_set, val_set


def compute_hyfactor_v2_errors_per_day(
    model: HyFactorJEPAv2,
    dataset: PatchedProfilesDataset,
    indices: Sequence[int],
    device: str,
    batch_size: int = 64,
) -> List[Tuple[float, float, float, str, object]]:
    """
    Compute per-day factor errors (local L1, hyperbolic seasonal/population distance)
    for HyFactor-JEPA v2.
    """
    model.eval()
    loader = DataLoader(
        torch.utils.data.Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    results: List[Tuple[float, float, float, str, object]] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            patches, meter_idx, dow, month, is_weekend = batch
            patches = patches.to(device)
            meter_idx = meter_idx.to(device)
            dow = dow.to(device)
            month = month.to(device)
            is_weekend = is_weekend.to(device)

            bsz, n_patches, _ = patches.shape
            mask = model._sample_mask(bsz, n_patches, patches.device)

            b_ctx = model.online_encoder(
                patches, meter_idx, dow, month, is_weekend, mask=mask
            )
            b_full = model.online_encoder(
                patches, meter_idx, dow, month, is_weekend, mask=None
            )
            with torch.no_grad():
                u = model.target_encoder(
                    patches, meter_idx, dow, month, is_weekend, mask=None
                )

            # Local errors (Euclidean)
            z_loc = model.loc_proj_ctx(b_ctx)
            t_loc = model.loc_proj_tgt(u)
            pred_loc = model.loc_predictor(z_loc)
            loc_err = torch.abs(pred_loc - t_loc)  # (B, N, Df)

            # Seasonal hyperbolic errors
            z_sea_ctx, t_sea, pred_sea = model._seasonal_branch(
                b_full, u, meter_idx
            )
            sea_dist = poincare_distance(pred_sea, t_sea, model.curvature)  # (B, N)

            # Population hyperbolic errors
            z_pop_ctx, t_pop, pred_pop = model._population_branch(
                b_full, u, meter_idx, dow, is_weekend
            )
            pop_dist = poincare_distance(pred_pop, t_pop, model.curvature)  # (B, N)

            loc_score = loc_err.mean(dim=(1, 2)).cpu().numpy()
            sea_score = sea_dist.mean(dim=1).cpu().numpy()
            pop_score = pop_dist.mean(dim=1).cpu().numpy()

            subset: torch.utils.data.Subset[PatchedProfilesDataset] = loader.dataset  # type: ignore[assignment]
            global_indices = subset.indices[
                batch_idx * loader.batch_size : batch_idx * loader.batch_size + len(
                    loc_score
                )
            ]

            for i, gi in enumerate(global_indices):
                meta: PatchedSampleMeta = dataset.meta[gi]
                results.append(
                    (
                        float(loc_score[i]),
                        float(sea_score[i]),
                        float(pop_score[i]),
                        meta.meter_id,
                        meta.date.date(),
                    )
                )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "HyFactor-JEPA v2 (refined seasonal/population context) on "
            "LCL smart-meter daily profiles."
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

    val_indices = list(val_set.indices)
    print(f"\nComputing factor errors on {len(val_indices)} validation days ...")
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

    def _report_stats(name: str, arr: np.ndarray) -> None:
        print(
            f"{name}: mean={arr.mean():.4f}, std={arr.std():.4f}, "
            f"min={arr.min():.4f}, max={arr.max():.4f}"
        )

    print("\nValidation factor error statistics (HyFactor-JEPA v2):")
    _report_stats("local", loc_errs)
    _report_stats("seasonal (hyperbolic distance)", sea_errs)
    _report_stats("population (hyperbolic distance)", pop_errs)

    eps = 1e-6
    loc_z = (loc_errs - loc_errs.mean()) / (loc_errs.std() + eps)
    sea_z = (sea_errs - sea_errs.mean()) / (sea_errs.std() + eps)
    pop_z = (pop_errs - pop_errs.mean()) / (pop_errs.std() + eps)
    combined = (loc_z + sea_z + pop_z) / 3.0

    scored = [
        (float(combined[i]), errors[i][3], errors[i][4], loc_errs[i], sea_errs[i], pop_errs[i])
        for i in range(len(errors))
    ]
    scored.sort(key=lambda x: x[0], reverse=True)

    k = min(args.top_k, len(scored))
    print(f"\nTop {k} most anomalous validation days by HyFactor-JEPA v2 combined score:")
    for rank, (score, meter_id, date, l, s, p) in enumerate(scored[:k], start=1):
        print(
            f"  {rank}. meter={meter_id}, date={date}, "
            f"score={score:.4f} (loc={l:.4f}, sea={s:.4f}, pop={p:.4f})"
        )


if __name__ == "__main__":
    main()
