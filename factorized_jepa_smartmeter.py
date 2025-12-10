"""
Factorized JEPA (F-JEPA) on smart-meter daily profiles.

This script implements the Euclidean Factorized-JEPA design from
``new_ideas_to_try.md`` on top of the existing LCL smart-meter pipeline:

- Uses the same LCL daily profile extraction as ``jepa_smartmeter.py``.
- Tokenizes each normalized daily profile into non-overlapping patches.
- Runs a Transformer encoder with an EMA (target) copy.
- Builds three Euclidean branches on top of the encoder outputs:
  * local (masked-patch JEPA),
  * seasonal (per-meter history / typical behaviour),
  * population (across-meter typical behaviour).
- Trains using a weighted sum of branch losses and a simple disentanglement
  penalty between factor latents.

At the end of training it reports per-day anomaly-style scores based on the
factor prediction errors on a validation split.

Example:

  python factorized_jepa_smartmeter.py \\
    --data-dir lcl_data \\
    --n-households 5 \\
    --max-days-per-household 30 \\
    --patch-len 4 \\
    --epochs 3 \\
    --batch-size 32
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

from jepa_smartmeter import (  # type: ignore[import]
    DailyProfile,
    load_daily_profiles,
    normalize_profiles,
)


@dataclass
class PatchedSampleMeta:
    """Lightweight metadata for one daily profile."""

    meter_id: str
    date: pd.Timestamp


class PatchedProfilesDataset(Dataset):
    """
    Dataset of daily profiles converted to fixed-length patch sequences.

    Each item is:
      - patches: (N, P) float32 tensor,
      - meter_idx: () int64,
      - dow: () int64 in [0, 6],
      - month: () int64 in [1, 12],
      - is_weekend: () int64 in {0, 1}.
    """

    def __init__(self, profiles: Sequence[DailyProfile], patch_len: int = 4):
        if not profiles:
            raise ValueError("PatchedProfilesDataset received no profiles.")
        if patch_len <= 0:
            raise ValueError("patch_len must be positive.")

        # Keep only profiles whose length is divisible by patch_len
        usable: List[DailyProfile] = []
        for p in profiles:
            if p.values.shape[0] % patch_len == 0:
                usable.append(p)
        if not usable:
            raise ValueError(
                f"No profiles have length divisible by patch_len={patch_len}."
            )

        self.patch_len = patch_len

        values_list: List[np.ndarray] = []
        meter_ids: List[str] = []
        dates: List[pd.Timestamp] = []
        for p in usable:
            values_list.append(p.values.astype(np.float32))
            meter_ids.append(str(p.meter_id))
            dates.append(pd.Timestamp(p.date))

        values = np.stack(values_list, axis=0)  # (N_days, T)
        n_days, total_steps = values.shape
        n_patches = total_steps // patch_len
        values = values.reshape(n_days, n_patches, patch_len)

        self.patches = torch.from_numpy(values)  # (N_days, N_patches, P)
        self.n_patches = n_patches

        # Meter id → index mapping for embeddings
        unique_meters = sorted(set(meter_ids))
        self.meter_to_idx: Dict[str, int] = {
            mid: i for i, mid in enumerate(unique_meters)
        }
        self.idx_to_meter: List[str] = unique_meters
        meter_idx = [self.meter_to_idx[mid] for mid in meter_ids]
        self.meter_idx = torch.tensor(meter_idx, dtype=torch.long)
        self.num_meters = len(unique_meters)

        # Calendar features
        dts = [pd.Timestamp(d) for d in dates]
        dow = np.array([d.dayofweek for d in dts], dtype=np.int64)  # 0=Mon
        month = np.array([d.month for d in dts], dtype=np.int64)  # 1..12
        is_weekend = (dow >= 5).astype(np.int64)
        self.dow = torch.from_numpy(dow)
        self.month = torch.from_numpy(month)
        self.is_weekend = torch.from_numpy(is_weekend)

        self.meta: List[PatchedSampleMeta] = [
            PatchedSampleMeta(meter_id=m, date=d) for m, d in zip(meter_ids, dts)
        ]

    def __len__(self) -> int:
        return self.patches.shape[0]

    def __getitem__(self, idx: int):
        return (
            self.patches[idx],  # (N_patches, P)
            self.meter_idx[idx],
            self.dow[idx],
            self.month[idx],
            self.is_weekend[idx],
        )


class PatchTransformerEncoder(nn.Module):
    """
    Patch tokenizer + Transformer encoder over patch sequences.

    The forward signature matches the dataset output, with an optional
    binary mask over patch positions. Masked positions are replaced by
    a learned mask token embedding.
    """

    def __init__(
        self,
        patch_len: int,
        n_patches: int,
        num_meters: int,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.n_patches = n_patches

        self.patch_mlp = nn.Sequential(
            nn.Linear(patch_len, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        self.pos_embed = nn.Embedding(n_patches, d_model)
        self.meter_embed = nn.Embedding(num_meters, d_model)
        self.dow_embed = nn.Embedding(7, d_model)
        self.month_embed = nn.Embedding(12, d_model)
        self.weekend_embed = nn.Embedding(2, d_model)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(
        self,
        patches: torch.Tensor,
        meter_idx: torch.Tensor,
        dow: torch.Tensor,
        month: torch.Tensor,
        is_weekend: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        patches: (B, N, P)
        meter_idx: (B,)
        dow: (B,)
        month: (B,)
        is_weekend: (B,)
        mask: optional (B, N) bool tensor, True = masked.

        Returns
        -------
        encoded: (B, N, d_model)
        """
        bsz, n_patches, p_len = patches.shape
        if n_patches != self.n_patches or p_len != self.patch_len:
            raise ValueError(
                f"Expected patches of shape (B, {self.n_patches}, {self.patch_len}), "
                f"got {patches.shape}"
            )

        x = self.patch_mlp(patches)  # (B, N, d_model)

        # Add embeddings
        pos_ids = torch.arange(
            self.n_patches, device=patches.device, dtype=torch.long
        ).unsqueeze(0).expand(bsz, -1)

        x = (
            x
            + self.pos_embed(pos_ids)
            + self.meter_embed(meter_idx.unsqueeze(1))
            + self.dow_embed(dow.unsqueeze(1))
            + self.month_embed((month - 1).clamp(min=0, max=11).unsqueeze(1))
            + self.weekend_embed(is_weekend.unsqueeze(1))
        )

        if mask is not None:
            if mask.shape != (bsz, self.n_patches):
                raise ValueError(
                    f"mask shape must be (B,{self.n_patches}), got {mask.shape}"
                )
            mask_token = self.mask_token.expand(bsz, self.n_patches, -1)
            x = torch.where(mask.unsqueeze(-1), mask_token, x)

        out = self.encoder(x)  # (B, N, d_model)
        return out


def ema_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    """
    In-place EMA update: target <- tau * target + (1 - tau) * online.
    """
    with torch.no_grad():
        for p_t, p_o in zip(target.parameters(), online.parameters()):
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)


def cross_covariance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Compute cross-covariance matrix Cov(a, b) over the first dimension.

    a: (N, Da), b: (N, Db)
    returns: (Da, Db)
    """
    if a.shape[0] != b.shape[0]:
        raise ValueError("a and b must have the same number of samples.")
    a_centered = a - a.mean(dim=0, keepdim=True)
    b_centered = b - b.mean(dim=0, keepdim=True)
    n = a.shape[0]
    cov = a_centered.T @ b_centered / max(1, n - 1)
    return cov


class FactorizedJEPA(nn.Module):
    """
    Euclidean Factorized-JEPA with local, seasonal, and population branches.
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
        lambda_loc: float = 1.0,
        lambda_sea: float = 1.0,
        lambda_pop: float = 1.0,
        lambda_dis: float = 0.1,
    ):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.ema_tau = ema_tau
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
        # Initialize target encoder with same weights
        self.target_encoder.load_state_dict(self.online_encoder.state_dict())
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # Local branch
        self.loc_proj_ctx = nn.Linear(d_model, factor_dim)
        self.loc_proj_tgt = nn.Linear(d_model, factor_dim)
        self.loc_predictor = nn.Sequential(
            nn.Linear(factor_dim, factor_dim),
            nn.ReLU(),
            nn.Linear(factor_dim, factor_dim),
        )

        # Seasonal branch
        self.sea_proj_ctx = nn.Linear(d_model, factor_dim)
        self.sea_proj_tgt = nn.Linear(d_model, factor_dim)
        self.sea_predictor = nn.Sequential(
            nn.Linear(factor_dim, factor_dim),
            nn.ReLU(),
            nn.Linear(factor_dim, factor_dim),
        )

        # Population branch
        self.pop_proj_ctx = nn.Linear(d_model, factor_dim)
        self.pop_proj_tgt = nn.Linear(d_model, factor_dim)
        self.pop_predictor = nn.Sequential(
            nn.Linear(factor_dim, factor_dim),
            nn.ReLU(),
            nn.Linear(factor_dim, factor_dim),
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
        Single forward pass computing factor losses for a batch.

        Returns total loss and a dict of individual components.
        """
        device = patches.device
        bsz, n_patches, _ = patches.shape
        mask = self._sample_mask(bsz, n_patches, device)

        # Online encoder: masked context for local branch, full for global branches.
        b_ctx = self.online_encoder(
            patches, meter_idx, dow, month, is_weekend, mask=mask
        )  # (B, N, d_model)
        b_full = self.online_encoder(
            patches, meter_idx, dow, month, is_weekend, mask=None
        )

        # EMA target encoder (no mask)
        with torch.no_grad():
            u = self.target_encoder(patches, meter_idx, dow, month, is_weekend, mask=None)

        # Local branch -----------------------------------------------------
        z_loc = self.loc_proj_ctx(b_ctx)  # (B, N, Df)
        t_loc = self.loc_proj_tgt(u)
        pred_loc = self.loc_predictor(z_loc)

        loc_diff = torch.abs(pred_loc - t_loc)  # (B, N, Df)
        if mask.any():
            # Use only masked patch positions when computing the local loss.
            loc_loss = loc_diff[mask].mean()
        else:
            loc_loss = loc_diff.mean()

        # Seasonal branch (per-meter average at each patch index) ----------
        z_sea_ctx, t_sea, pred_sea = self._seasonal_branch(b_full, u, meter_idx)
        sea_loss = torch.abs(pred_sea - t_sea).mean()

        # Population branch (batch-wide average at each patch index) -------
        z_pop_ctx, t_pop, pred_pop = self._population_branch(b_full, u)
        pop_loss = torch.abs(pred_pop - t_pop).mean()

        # Disentanglement between factors ---------------------------------
        # Flatten over (B, N)
        z_loc_flat = z_loc.reshape(-1, z_loc.shape[-1])
        z_sea_flat = z_sea_ctx.reshape(-1, z_sea_ctx.shape[-1])
        z_pop_flat = z_pop_ctx.reshape(-1, z_pop_ctx.shape[-1])

        cov_ls = cross_covariance(z_loc_flat, z_sea_flat)
        cov_lp = cross_covariance(z_loc_flat, z_pop_flat)
        cov_sp = cross_covariance(z_sea_flat, z_pop_flat)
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
        Seasonal branch: for each meter and patch index, use the batch-average
        context over days of that meter as seasonal context.
        """
        ctx = self.sea_proj_ctx(b_full)  # (B, N, Df)
        tgt = self.sea_proj_tgt(u)

        bsz, n_patches, d = ctx.shape
        z_ctx = torch.zeros_like(ctx)

        # For each meter in the batch, compute mean over its samples.
        unique_meters = meter_idx.unique()
        for m in unique_meters:
            mask = meter_idx == m  # (B,)
            if mask.sum() == 0:
                continue
            group_ctx = ctx[mask]  # (G, N, Df)
            mean_ctx = group_ctx.mean(dim=0, keepdim=True)  # (1, N, Df)
            z_ctx[mask] = mean_ctx.expand(group_ctx.shape[0], n_patches, d)

        pred = self.sea_predictor(z_ctx)
        return z_ctx, tgt, pred

    def _population_branch(
        self,
        b_full: torch.Tensor,
        u: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Population branch: batch-wide average context per patch index.
        """
        ctx = self.pop_proj_ctx(b_full)  # (B, N, Df)
        tgt = self.pop_proj_tgt(u)

        mean_ctx = ctx.mean(dim=0, keepdim=True)  # (1, N, Df)
        z_ctx = mean_ctx.expand_as(ctx)
        pred = self.pop_predictor(z_ctx)
        return z_ctx, tgt, pred


def train_factorized_jepa(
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
    lambda_loc: float = 1.0,
    lambda_sea: float = 1.0,
    lambda_pop: float = 1.0,
    lambda_dis: float = 0.1,
) -> Tuple[FactorizedJEPA, torch.utils.data.Subset, torch.utils.data.Subset]:
    """
    Train Factorized-JEPA on patched daily profiles.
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

    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, drop_last=False
    )

    model = FactorizedJEPA(
        patch_len=dataset.patch_len,
        n_patches=dataset.n_patches,
        num_meters=dataset.num_meters,
        d_model=d_model,
        factor_dim=factor_dim,
        mask_ratio=mask_ratio,
        ema_tau=ema_tau,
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

            # EMA update of target encoder
            ema_update(model.target_encoder, model.online_encoder, model.ema_tau)

            train_loss += loss.item()
            for k in train_stats:
                train_stats[k] += float(stats[k])
            n_batches += 1

        avg_train_loss = train_loss / max(1, n_batches)
        avg_stats = {k: v / max(1, n_batches) for k, v in train_stats.items()}

        # Validation (no EMA updates)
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


def compute_factor_errors_per_day(
    model: FactorizedJEPA,
    dataset: PatchedProfilesDataset,
    indices: Sequence[int],
    device: str,
    batch_size: int = 64,
) -> List[Tuple[float, float, float, str, object]]:
    """
    Compute per-day factor errors (local, seasonal, population) on the given indices.

    Returns a list of (loc_err, sea_err, pop_err, meter_id, date).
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

            # Re-run forward but keep factor-wise losses per sample.
            bsz, n_patches, _ = patches.shape

            # Sample a fresh mask for evaluation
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

            # Local errors
            z_loc = model.loc_proj_ctx(b_ctx)
            t_loc = model.loc_proj_tgt(u)
            pred_loc = model.loc_predictor(z_loc)
            loc_err = torch.abs(pred_loc - t_loc)  # (B, N, Df)

            # Seasonal errors
            z_sea_ctx, t_sea, pred_sea = model._seasonal_branch(b_full, u, meter_idx)
            sea_err = torch.abs(pred_sea - t_sea)

            # Population errors
            z_pop_ctx, t_pop, pred_pop = model._population_branch(b_full, u)
            pop_err = torch.abs(pred_pop - t_pop)

            # Aggregate per sample: mean over patches and latent dims
            loc_score = loc_err.mean(dim=(1, 2)).cpu().numpy()
            sea_score = sea_err.mean(dim=(1, 2)).cpu().numpy()
            pop_score = pop_err.mean(dim=(1, 2)).cpu().numpy()

            # Recover metadata indices for this batch
            subset: torch.utils.data.Subset[PatchedProfilesDataset] = loader.dataset  # type: ignore[assignment]
            global_indices = subset.indices[
                batch_idx * loader.batch_size : batch_idx * loader.batch_size + len(
                    loc_score
                )
            ]

            for i, gi in enumerate(global_indices):
                meta = dataset.meta[gi]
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
        description="Factorized JEPA (Euclidean) on LCL smart-meter daily profiles."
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

    model, train_set, val_set = train_factorized_jepa(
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
        lambda_loc=args.lambda_loc,
        lambda_sea=args.lambda_sea,
        lambda_pop=args.lambda_pop,
        lambda_dis=args.lambda_dis,
    )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Compute factor errors on validation subset
    val_indices = list(val_set.indices)
    print(f"\nComputing factor errors on {len(val_indices)} validation days ...")
    errors = compute_factor_errors_per_day(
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

    print("\nValidation factor error statistics:")
    _report_stats("local", loc_errs)
    _report_stats("seasonal", sea_errs)
    _report_stats("population", pop_errs)

    # Simple combined anomaly score (z-scored per factor, then averaged)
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
    print(f"\nTop {k} most anomalous validation days by F-JEPA combined score:")
    for rank, (score, meter_id, date, l, s, p) in enumerate(scored[:k], start=1):
        print(
            f"  {rank}. meter={meter_id}, date={date}, "
            f"score={score:.4f} (loc={l:.4f}, sea={s:.4f}, pop={p:.4f})"
        )


if __name__ == "__main__":
    main()
