"""
JEPA-style self-supervised anomaly detection on smart-meter daily load profiles.

The script:
- loads a subset of the UK Power Networks Low Carbon London (LCL) smart-meter CSV files,
- builds normalized daily profiles (48 half-hourly readings per day),
- trains a joint embedding predictive encoder–predictor on context vs. target segments, and
- reports latent-space prediction errors as anomaly-style scores on a validation split.

Run ``python jepa_smartmeter.py --help`` for an overview of command-line parameters.
"""

import argparse
import glob
import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency
    plt = None


@dataclass
class DailyProfile:
    meter_id: str
    date: pd.Timestamp
    values: np.ndarray  # shape (T,)


class DailyProfilesDataset(Dataset):
    """
    Dataset of daily profiles split into context and target segments.
    """

    def __init__(
        self,
        profiles: List[DailyProfile],
        context_fraction: float = 0.7,
        use_conditioning: bool = False,
    ):
        if not profiles:
            raise ValueError("No profiles provided to dataset.")
        self.context_fraction = context_fraction
        self.use_conditioning = use_conditioning
        # Stack values into single array for efficiency
        self.values = torch.from_numpy(
            np.stack([p.values for p in profiles], axis=0).astype(np.float32)
        )
        # Store lightweight, collatable metadata
        self.meta = [
            (str(p.meter_id), pd.Timestamp(p.date).to_pydatetime().date())
            for p in profiles
        ]
        # Global conditioning features per day (e.g., weekday, month, weekend flag)
        dates = [pd.Timestamp(p.date) for p in profiles]
        dow = np.array([d.dayofweek for d in dates], dtype=np.int64)  # 0=Mon
        month = np.array([d.month for d in dates], dtype=np.int64)  # 1..12
        is_weekend = (dow >= 5).astype(np.float32)
        dow_oh = np.eye(7, dtype=np.float32)[dow]  # (N, 7)
        month_oh = np.eye(12, dtype=np.float32)[month - 1]  # (N, 12)
        cond = np.concatenate(
            [dow_oh, month_oh, is_weekend[:, None]],
            axis=1,
        )  # (N, 7+12+1) = (N, 20)
        self.cond = torch.from_numpy(cond.astype(np.float32))
        self.cond_dim = self.cond.shape[1]

        self.total_steps = self.values.shape[1]
        self.context_steps = max(1, int(self.total_steps * self.context_fraction))

    def __len__(self) -> int:
        return self.values.shape[0]

    def __getitem__(self, idx: int):
        x = self.values[idx]  # (T,)
        context = x[: self.context_steps]
        target = x[self.context_steps :]
        if self.use_conditioning:
            cond = self.cond[idx]
            return context, target, cond
        return context, target


class TimeSeriesEncoder(nn.Module):
    """
    Simple per-time-step MLP encoder with temporal averaging.
    Maps variable-length 1D sequences to fixed-dimensional embeddings.
    """

    def __init__(self, hidden_dim: int = 64, emb_dim: int = 64):
        super().__init__()
        self.step_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.out = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T) sequence of values.
        returns: (B, D) normalized embedding.
        """
        h = self.step_mlp(x.unsqueeze(-1))  # (B, T, H)
        h = h.mean(dim=1)  # (B, H)
        z = self.out(h)  # (B, D)
        z = F.normalize(z, dim=-1)
        return z


class CNNTimeSeriesEncoder(nn.Module):
    """
    1D CNN encoder over the daily time axis with temporal averaging.
    """

    def __init__(self, hidden_dim: int = 64, emb_dim: int = 64):
        super().__init__()
        mid_channels = max(hidden_dim // 2, 16)
        self.conv = nn.Sequential(
            nn.Conv1d(1, mid_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(mid_channels, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.out = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T) sequence of values.
        """
        h = x.unsqueeze(1)  # (B, 1, T)
        h = self.conv(h)  # (B, H, T)
        h = h.mean(dim=2)  # (B, H)
        z = self.out(h)
        z = F.normalize(z, dim=-1)
        return z


class TransformerTimeSeriesEncoder(nn.Module):
    """
    Simple Transformer-based encoder over the daily time axis.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        emb_dim: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        max_len: int = 64,
    ):
        super().__init__()
        d_model = hidden_dim
        self.input_proj = nn.Linear(1, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * hidden_dim,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out = nn.Linear(d_model, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T) sequence of values.
        """
        b, t = x.shape
        h = self.input_proj(x.unsqueeze(-1))  # (B, T, d_model)
        if self.pos_embed.size(1) < t:
            # Extend positional embeddings if needed (should not usually happen for daily data).
            extra = self.pos_embed[:, -1:, :].expand(1, t - self.pos_embed.size(1), -1)
            pos = torch.cat([self.pos_embed, extra], dim=1)
        else:
            pos = self.pos_embed
        h = h + pos[:, :t, :]
        h = self.encoder(h)  # (B, T, d_model)
        h = h.mean(dim=1)  # (B, d_model)
        z = self.out(h)
        z = F.normalize(z, dim=-1)
        return z


class JEPAPredictor(nn.Module):
    """
    Predictor network mapping context embeddings to target embeddings.
    """

    def __init__(self, emb_dim: int = 64, hidden_dim: int = 128, cond_dim: int = 0):
        super().__init__()
        in_dim = emb_dim + cond_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, emb_dim),
        )

    def forward(self, z_context: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        if cond is not None:
            z_in = torch.cat([z_context, cond], dim=-1)
        else:
            z_in = z_context
        return self.net(z_in)


def find_value_column(columns: List[str]) -> str:
    for c in columns:
        if "KWH" in c.upper():
            return c
    raise ValueError(f"Could not find consumption column in: {columns}")


def load_daily_profiles_for_file(
    path: str,
    max_days_per_household: int | None = None,
    min_non_nan_ratio: float = 0.9,
) -> List[DailyProfile]:
    """
    Load one LCL CSV and extract daily profiles with 48 half-hourly slots.

    Parameters
    ----------
    path:
        Path to one ``LCL-June2015v2_*.csv`` file.
    max_days_per_household:
        Optional cap on how many consecutive days to keep for this household (limits runtime).
    min_non_nan_ratio:
        Minimum fraction of non-missing readings required within a day (after coercing non-numeric
        values such as ``'Null'`` to ``NaN``). Days below this threshold are discarded.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    value_col = find_value_column(list(df.columns))
    df["DateTime"] = pd.to_datetime(df["DateTime"])
    df = df.sort_values("DateTime")

    meter_id = str(df["LCLid"].iloc[0])

    # Keep only datetime and value column and coerce non-numeric entries (e.g., 'Null') to NaN
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    ts = (
        df[["DateTime", value_col]]
        .set_index("DateTime")
        .sort_index()[value_col]
    )

    # Resample to regular 30-minute grid
    ts = ts.resample("30T").mean()

    profiles: List[DailyProfile] = []

    all_days = ts.index.normalize().unique()
    if max_days_per_household is not None:
        all_days = all_days[:max_days_per_household]

    for day in all_days:
        day_start = pd.Timestamp(day)
        day_end = day_start + pd.Timedelta(days=1)
        day_slice = ts[(ts.index >= day_start) & (ts.index < day_end)]

        # Expect exactly 48 half-hour intervals
        if len(day_slice) != 48:
            continue

        non_nan_ratio = day_slice.notna().mean()
        if non_nan_ratio < min_non_nan_ratio:
            continue

        values = day_slice.ffill().bfill().to_numpy(dtype=np.float32)
        profiles.append(
            DailyProfile(
                meter_id=meter_id,
                date=day_start,
                values=values,
            )
        )

    return profiles


def load_daily_profiles(
    data_dir: str,
    n_households: int = 10,
    max_days_per_household: int | None = 60,
) -> List[DailyProfile]:
    """
    Load daily profiles for a small subset of households.

    Parameters
    ----------
    data_dir:
        Directory containing the ``LCL-June2015v2_*.csv`` files.
    n_households:
        Number of CSV files (households) to load from ``data_dir``.
    max_days_per_household:
        Maximum number of daily profiles to keep per household.
    """
    pattern = os.path.join(data_dir, "LCL-June2015v2_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    selected_files = files[:n_households]
    all_profiles: List[DailyProfile] = []

    for path in selected_files:
        print(f"Loading {path} ...")
        try:
            profiles = load_daily_profiles_for_file(
                path,
                max_days_per_household=max_days_per_household,
            )
            print(f"  -> extracted {len(profiles)} daily profiles")
            all_profiles.extend(profiles)
        except Exception as e:
            print(f"  -> skipped due to error: {e}")

    if not all_profiles:
        raise RuntimeError("No daily profiles extracted from selected files.")

    print(f"Total daily profiles: {len(all_profiles)}")
    return all_profiles


def normalize_profiles(profiles: List[DailyProfile]) -> Tuple[List[DailyProfile], float, float]:
    """
    Normalize all daily profiles globally to zero mean / unit std.

    Returns
    -------
    norm_profiles:
        New list of ``DailyProfile`` instances with normalized ``values``.
    mean:
        Global mean of all raw half-hourly readings (before normalization).
    std:
        Global standard deviation of all raw half-hourly readings (before normalization).
    """
    all_values = np.concatenate([p.values for p in profiles], axis=0)
    mean = float(all_values.mean())
    std = float(all_values.std() + 1e-6)

    norm_profiles: List[DailyProfile] = []
    for p in profiles:
        norm_values = (p.values - mean) / std
        norm_profiles.append(
            DailyProfile(
                meter_id=p.meter_id,
                date=p.date,
                values=norm_values.astype(np.float32),
            )
        )

    return norm_profiles, mean, std


def train_jepa(
    dataset: DailyProfilesDataset,
    emb_dim: int = 64,
    hidden_dim: int = 128,
    batch_size: int = 64,
    epochs: int = 5,
    lr: float = 1e-3,
    train_fraction: float = 0.8,
    device: str | None = None,
    encoder_type: str = "mlp",
):
    """
    Train a JEPA-style encoder–predictor on daily profiles.

    The encoder maps context and target segments of each normalized daily profile to
    embeddings, and the predictor regresses target embeddings from context embeddings
    using a mean-squared error loss in latent space.

    Parameters
    ----------
    dataset:
        ``DailyProfilesDataset`` of normalized daily profiles.
    emb_dim:
        Dimensionality of the latent embeddings produced by the encoder.
    hidden_dim:
        Hidden width for the encoder and predictor MLPs.
    batch_size:
        Number of daily profiles per optimization step.
    epochs:
        Number of full passes over the training split.
    lr:
        Learning rate for the Adam optimizer.
    train_fraction:
        Fraction of samples used for training; the remainder forms a validation split.
    device:
        Optional PyTorch device string (for example, ``\"cuda\"`` or ``\"cpu\"``).
    encoder_type:
        One of ``\"mlp\"``, ``\"cnn\"``, or ``\"transformer\"`` to choose the encoder architecture.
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

    # Choose encoder architecture
    encoder_type = encoder_type.lower()
    if encoder_type == "mlp":
        encoder_cls = TimeSeriesEncoder
        encoder_kwargs = {}
    elif encoder_type == "cnn":
        encoder_cls = CNNTimeSeriesEncoder
        encoder_kwargs = {}
    elif encoder_type == "transformer":
        encoder_cls = TransformerTimeSeriesEncoder
        encoder_kwargs = {}
    else:
        raise ValueError(f"Unknown encoder_type: {encoder_type}")

    cond_dim = dataset.cond_dim if getattr(dataset, "use_conditioning", False) else 0

    encoder = encoder_cls(hidden_dim=hidden_dim, emb_dim=emb_dim, **encoder_kwargs).to(
        device
    )
    predictor = JEPAPredictor(
        emb_dim=emb_dim, hidden_dim=hidden_dim, cond_dim=cond_dim
    ).to(device)

    params = list(encoder.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)

    for epoch in range(1, epochs + 1):
        encoder.train()
        predictor.train()
        train_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            if cond_dim > 0:
                context, target, cond = batch
                cond = cond.to(device)
            else:
                context, target = batch
                cond = None
            context = context.to(device)
            target = target.to(device)

            z_context = encoder(context)
            z_target = encoder(target)
            z_pred = predictor(z_context, cond=cond)

            loss = F.mse_loss(z_pred, z_target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        avg_train_loss = train_loss / max(1, n_batches)

        # Validation loss
        encoder.eval()
        predictor.eval()
        val_loss = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                if cond_dim > 0:
                    context, target, cond = batch
                    cond = cond.to(device)
                else:
                    context, target = batch
                    cond = None
                context = context.to(device)
                target = target.to(device)
                z_context = encoder(context)
                z_target = encoder(target)
                z_pred = predictor(z_context, cond=cond)
                loss = F.mse_loss(z_pred, z_target)
                val_loss += loss.item()
                n_val_batches += 1

        avg_val_loss = val_loss / max(1, n_val_batches)
        print(
            f"Epoch {epoch}/{epochs} - "
            f"train loss: {avg_train_loss:.4f} - val loss: {avg_val_loss:.4f}"
        )

    return encoder, predictor, train_set, val_set


def compute_prediction_errors(
    encoder: TimeSeriesEncoder,
    predictor: JEPAPredictor,
    dataset: DailyProfilesDataset,
    indices: List[int],
    device: str,
) -> List[Tuple[float, str, object, int]]:
    """
    Compute JEPA prediction errors for the given subset of indices.
    Returns list of (error, meter_id, date).
    """
    encoder.eval()
    predictor.eval()

    errors: List[Tuple[float, str, object, int]] = []

    with torch.no_grad():
        cond_dim = dataset.cond_dim if getattr(dataset, "use_conditioning", False) else 0
        for idx in indices:
            x = dataset.values[idx]
            context = x[: dataset.context_steps].unsqueeze(0).to(device)
            target = x[dataset.context_steps :].unsqueeze(0).to(device)
            meter_id, date = dataset.meta[idx]

            if cond_dim > 0:
                cond = dataset.cond[idx].unsqueeze(0).to(device)
            else:
                cond = None

            z_context = encoder(context)
            z_target = encoder(target)
            z_pred = predictor(z_context, cond=cond)

            err = torch.norm(z_pred - z_target, dim=-1).item()
            errors.append((err, meter_id, date, idx))

    return errors


def compute_full_embeddings(
    encoder: TimeSeriesEncoder,
    dataset: DailyProfilesDataset,
    device: str,
    batch_size: int = 256,
) -> np.ndarray:
    """
    Compute encoder embeddings for full daily profiles (all time steps).

    Parameters
    ----------
    encoder:
        Trained ``TimeSeriesEncoder``.
    dataset:
        ``DailyProfilesDataset`` providing normalized daily profiles.
    device:
        PyTorch device string.
    batch_size:
        Batch size for embedding computation.
    """
    encoder.eval()
    values = dataset.values.to(device)
    all_embeddings: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, values.shape[0], batch_size):
            end = min(start + batch_size, values.shape[0])
            x = values[start:end]
            z = encoder(x)  # (B, D)
            all_embeddings.append(z.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0)


def run_embedding_anomaly_detectors(
    train_embeddings: np.ndarray,
    val_embeddings: np.ndarray,
    val_indices: List[int],
    dataset: DailyProfilesDataset,
    top_k: int = 5,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[float, str, object, int]], List[Tuple[float, str, object, int]]]:
    """
    Fit LOF and Isolation Forest on training embeddings and report validation scores.

    Returns
    -------
    lof_scores, iso_scores:
        Arrays of anomaly scores for validation embeddings.
    lof_entries, iso_entries:
        Sorted lists of (score, meter_id, date, idx) for validation samples.
    """
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import LocalOutlierFactor
    except ImportError:
        print(
            "scikit-learn is not installed; skipping LOF and Isolation Forest "
            "embedding-based anomaly scores."
        )
        return

    # LOF (novelty detection)
    lof = LocalOutlierFactor(
        n_neighbors=20,
        novelty=True,
    )
    lof.fit(train_embeddings)
    lof_scores = -lof.score_samples(val_embeddings)  # larger = more anomalous

    # Isolation Forest
    iso = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=0,
    )
    iso.fit(train_embeddings)
    iso_scores = -iso.score_samples(val_embeddings)  # larger = more anomalous

    # Attach metadata and sort
    lof_entries: List[Tuple[float, str, object, int]] = []
    iso_entries: List[Tuple[float, str, object, int]] = []
    for score, idx in zip(lof_scores, val_indices):
        meter_id, date = dataset.meta[idx]
        lof_entries.append((float(score), meter_id, date, idx))
    for score, idx in zip(iso_scores, val_indices):
        meter_id, date = dataset.meta[idx]
        iso_entries.append((float(score), meter_id, date, idx))
    lof_entries.sort(key=lambda x: x[0], reverse=True)
    iso_entries.sort(key=lambda x: x[0], reverse=True)

    def _report(name: str, scores: np.ndarray, entries: List[Tuple[float, str, object, int]]):
        stats = (
            float(scores.mean()),
            float(scores.std()),
            float(scores.min()),
            float(scores.max()),
        )
        print(
            f"\n{name} anomaly scores on validation embeddings:\n"
            f"  mean={stats[0]:.4f}, std={stats[1]:.4f}, "
            f"min={stats[2]:.4f}, max={stats[3]:.4f}"
        )

        k = min(top_k, len(entries))
        print(f"Top {k} most 'anomalous' validation days by {name} score:")
        for rank, (score, meter_id, date, _) in enumerate(entries[:k], start=1):
            print(f"  {rank}. meter={meter_id}, date={date}, score={score:.4f}")

    _report("LOF (embedding space)", lof_scores, lof_entries)
    _report("IsolationForest (embedding space)", iso_scores, iso_entries)

    return lof_scores, iso_scores, lof_entries, iso_entries


def run_raw_profile_anomaly_detectors(
    dataset: DailyProfilesDataset,
    train_indices: List[int],
    val_indices: List[int],
    top_k: int = 5,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[float, str, object, int]], List[Tuple[float, str, object, int]]]:
    """
    Fit LOF and Isolation Forest directly on raw daily profiles (48-D vectors).

    Returns
    -------
    lof_scores, iso_scores:
        Arrays of anomaly scores for validation daily profiles.
    lof_entries, iso_entries:
        Sorted lists of (score, meter_id, date, idx) for validation samples.
    """
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import LocalOutlierFactor
    except ImportError:
        print(
            "scikit-learn is not installed; skipping LOF and Isolation Forest "
            "raw-profile anomaly scores."
        )
        return

    X = dataset.values.cpu().numpy()
    X_train = X[train_indices]
    X_val = X[val_indices]

    # LOF (novelty detection) on raw profiles
    lof = LocalOutlierFactor(
        n_neighbors=20,
        novelty=True,
    )
    lof.fit(X_train)
    lof_scores = -lof.score_samples(X_val)

    # Isolation Forest on raw profiles
    iso = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=0,
    )
    iso.fit(X_train)
    iso_scores = -iso.score_samples(X_val)

    lof_entries: List[Tuple[float, str, object, int]] = []
    iso_entries: List[Tuple[float, str, object, int]] = []
    for score, idx in zip(lof_scores, val_indices):
        meter_id, date = dataset.meta[idx]
        lof_entries.append((float(score), meter_id, date, idx))
    for score, idx in zip(iso_scores, val_indices):
        meter_id, date = dataset.meta[idx]
        iso_entries.append((float(score), meter_id, date, idx))
    lof_entries.sort(key=lambda x: x[0], reverse=True)
    iso_entries.sort(key=lambda x: x[0], reverse=True)

    def _report(name: str, scores: np.ndarray, entries: List[Tuple[float, str, object, int]]):
        stats = (
            float(scores.mean()),
            float(scores.std()),
            float(scores.min()),
            float(scores.max()),
        )
        print(
            f"\n{name} anomaly scores on raw daily profiles:\n"
            f"  mean={stats[0]:.4f}, std={stats[1]:.4f}, "
            f"min={stats[2]:.4f}, max={stats[3]:.4f}"
        )

        k = min(top_k, len(entries))
        print(f"Top {k} most 'anomalous' validation days by {name} score:")
        for rank, (score, meter_id, date, _) in enumerate(entries[:k], start=1):
            print(f"  {rank}. meter={meter_id}, date={date}, score={score:.4f}")

    _report("LOF (raw profile)", lof_scores, lof_entries)
    _report("IsolationForest (raw profile)", iso_scores, iso_entries)

    return lof_scores, iso_scores, lof_entries, iso_entries


def main():
    """
    Entry point for running the JEPA-style experiment from the command line.

    The most important parameters are:
    - ``--data-dir``: where the LCL CSV files live (default: ``lcl_data``)
    - ``--n-households`` / ``--max-days-per-household``: control subset size
    - ``--context-fraction``: how much of each day is treated as context versus target

    Use ``python jepa_smartmeter.py --help`` to see all options and defaults.
    """
    parser = argparse.ArgumentParser(
        description=(
            "JEPA-style encoder–predictor for smart-meter daily profiles.\n"
            "Loads a subset of the LCL dataset, trains a latent predictive model on "
            "context vs. target segments, and reports latent prediction errors as "
            "anomaly-style scores on a validation split."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="lcl_data",
        help=(
            "Directory containing the LCL-June2015v2_*.csv files "
            "(default: ./lcl_data)."
        ),
    )
    parser.add_argument(
        "--n-households",
        type=int,
        default=10,
        help=(
            "Number of household CSV files to load from data-dir "
            "(limits experiment size)."
        ),
    )
    parser.add_argument(
        "--max-days-per-household",
        type=int,
        default=60,
        help=(
            "Maximum number of daily profiles per household "
            "(limits experiment size)."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Training batch size (number of daily profiles per step).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (full passes over training split).",
    )
    parser.add_argument(
        "--emb-dim",
        type=int,
        default=64,
        help="Dimensionality of latent embeddings produced by the encoder.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=128,
        help="Hidden dimension for encoder and predictor MLPs.",
    )
    parser.add_argument(
        "--context-fraction",
        type=float,
        default=0.7,
        help=(
            "Fraction of time steps per day used as context; the remainder is "
            "treated as the target segment to predict in latent space."
        ),
    )
    parser.add_argument(
        "--encoder-type",
        type=str,
        default="mlp",
        choices=["mlp", "cnn", "transformer"],
        help="Encoder backbone: 'mlp' (default), 'cnn', or 'transformer'.",
    )
    parser.add_argument(
        "--conditioning",
        action="store_true",
        help=(
            "If set, condition the JEPA predictor on simple calendar features "
            "(weekday, month, weekend flag)."
        ),
    )
    parser.add_argument(
        "--verbose-visuals",
        action="store_true",
        help=(
            "If set, print detailed textual descriptions of all generated "
            "visualizations (in addition to saving PNGs under ./figures)."
        ),
    )
    args = parser.parse_args()

    profiles = load_daily_profiles(
        data_dir=args.data_dir,
        n_households=args.n_households,
        max_days_per_household=args.max_days_per_household,
    )
    profiles, mean, std = normalize_profiles(profiles)
    print(f"Global normalization: mean={mean:.4f}, std={std:.4f}")

    dataset = DailyProfilesDataset(
        profiles=profiles,
        context_fraction=args.context_fraction,
        use_conditioning=args.conditioning,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, predictor, train_set, val_set = train_jepa(
        dataset=dataset,
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        device=device,
        encoder_type=args.encoder_type,
    )

    # Compute prediction-based anomaly scores on validation split
    train_indices = [int(i) for i in train_set.indices]  # type: ignore[attr-defined]
    val_indices = [int(i) for i in val_set.indices]  # type: ignore[attr-defined]
    errors = compute_prediction_errors(
        encoder=encoder,
        predictor=predictor,
        dataset=dataset,
        indices=val_indices,
        device=device,
    )

    if not errors:
        print("No validation samples to evaluate.")
        return

    errors_sorted = sorted(errors, key=lambda x: x[0], reverse=True)
    errs_only = [e[0] for e in errors_sorted]
    print(
        f"Validation JEPA prediction error statistics "
        f"(L2 distance in latent space):\n"
        f"  mean={np.mean(errs_only):.4f}, "
        f"std={np.std(errs_only):.4f}, "
        f"min={np.min(errs_only):.4f}, "
        f"max={np.max(errs_only):.4f}"
    )

    top_k = min(5, len(errors_sorted))
    print(f"\nTop {top_k} most 'anomalous' validation days by latent prediction error:")
    for rank, (err, meter_id, date, _) in enumerate(errors_sorted[:top_k], start=1):
        print(f"  {rank}. meter={meter_id}, date={date}, error={err:.4f}")

    # Baseline: LOF / Isolation Forest on raw daily profiles
    raw_lof_scores, raw_iso_scores, raw_lof_entries, raw_iso_entries = run_raw_profile_anomaly_detectors(
        dataset=dataset,
        train_indices=train_indices,
        val_indices=val_indices,
    )

    # JEPA-based: embeddings for full daily profiles + LOF / Isolation Forest
    embeddings = compute_full_embeddings(encoder, dataset, device=device)
    train_emb = embeddings[train_indices]
    val_emb = embeddings[val_indices]
    emb_lof_scores, emb_iso_scores, emb_lof_entries, emb_iso_entries = run_embedding_anomaly_detectors(
        train_embeddings=train_emb,
        val_embeddings=val_emb,
        val_indices=val_indices,
        dataset=dataset,
    )

    # Optional visualizations
    if plt is None:
        print(
            "\nmatplotlib is not installed; skipping score/profile visualizations."
        )
        return

    os.makedirs("figures", exist_ok=True)

    # 1) Histograms of anomaly scores
    latent_errors = np.array([e[0] for e in errors])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))

    axes[0].hist(latent_errors, bins=30, color="tab:blue", alpha=0.8)
    axes[0].set_title("JEPA latent prediction error")
    axes[0].set_xlabel("L2 error")
    axes[0].set_ylabel("Count")

    axes[1].hist(raw_lof_scores, bins=30, alpha=0.6, label="LOF raw")
    axes[1].hist(raw_iso_scores, bins=30, alpha=0.6, label="IF raw")
    axes[1].set_title("Raw daily profile scores")
    axes[1].set_xlabel("Score")
    axes[1].legend()

    axes[2].hist(emb_lof_scores, bins=30, alpha=0.6, label="LOF emb")
    axes[2].hist(emb_iso_scores, bins=30, alpha=0.6, label="IF emb")
    axes[2].set_title("Embedding-space scores")
    axes[2].set_xlabel("Score")
    axes[2].legend()

    plt.tight_layout()
    hist_path = os.path.join("figures", "anomaly_score_histograms.png")
    fig.savefig(hist_path)
    plt.close(fig)

    if args.verbose_visuals:
        print(f"\n[VIS] Saved histograms to {hist_path}")
        print(
            "  JEPA latent error: "
            f"mean={latent_errors.mean():.4f}, std={latent_errors.std():.4f}, "
            f"min={latent_errors.min():.4f}, max={latent_errors.max():.4f}"
        )
        print(
            "  LOF raw scores: "
            f"mean={raw_lof_scores.mean():.4f}, std={raw_lof_scores.std():.4f}, "
            f"min={raw_lof_scores.min():.4f}, max={raw_lof_scores.max():.4f}"
        )
        print(
            "  LOF emb scores: "
            f"mean={emb_lof_scores.mean():.4f}, std={emb_lof_scores.std():.4f}, "
            f"min={emb_lof_scores.min():.4f}, max={emb_lof_scores.max():.4f}"
        )

    # 2) Daily profiles for top anomalies from two methods
    def _plot_top_profiles(entries, title, filename, top_n=3):
        k = min(top_n, len(entries))
        if k == 0:
            return
        fig, axes = plt.subplots(k, 1, figsize=(8, 2.5 * k), sharex=True)
        if k == 1:
            axes = [axes]
        hours = np.arange(dataset.values.shape[1]) * 0.5  # 48 half-hours -> 24 h
        for ax, (score, meter_id, date, idx) in zip(axes, entries[:k]):
            vals = dataset.values[idx].cpu().numpy()
            ax.plot(hours, vals, marker="o")
            ax.set_ylabel("norm. kWh/hh")
            ax.set_title(f"{meter_id} {date} (score={score:.4f})")
        axes[-1].set_xlabel("Hours since midnight")
        fig.suptitle(title)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        out_path = os.path.join("figures", filename)
        fig.savefig(out_path)
        plt.close(fig)

        if args.verbose_visuals:
            print(f"[VIS] Saved top-profile figure to {out_path} ({title})")

    _plot_top_profiles(
        raw_lof_entries,
        "Top LOF anomalies (raw profiles, validation)",
        "top_lof_raw_profiles.png",
    )
    _plot_top_profiles(
        emb_lof_entries,
        "Top LOF anomalies (embedding space, validation)",
        "top_lof_embedding_profiles.png",
    )

    # 3) Score-vs-rank curves for all detectors
    metric_names = [
        "JEPA latent error",
        "LOF raw",
        "IF raw",
        "LOF emb",
        "IF emb",
    ]
    metric_values = [
        np.sort(latent_errors)[::-1],
        np.sort(raw_lof_scores)[::-1],
        np.sort(raw_iso_scores)[::-1],
        np.sort(emb_lof_scores)[::-1],
        np.sort(emb_iso_scores)[::-1],
    ]
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, vals in zip(metric_names, metric_values):
        ax.plot(np.arange(len(vals)), vals, label=name)
    ax.set_xlabel("Validation sample rank (descending score)")
    ax.set_ylabel("Score")
    ax.set_title("Anomaly score vs. rank")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join("figures", "anomaly_score_rank_curves.png"))
    plt.close(fig)

    if args.verbose_visuals:
        print(
            "[VIS] Saved anomaly_score_rank_curves.png "
            "(score vs rank for all detectors)."
        )

    # 4) t-SNE of embeddings, colored by embedding-space LOF scores
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        return

    if len(val_emb) >= 2:
        perplexity = min(30, len(val_emb) - 1)
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=0,
            init="random",
            learning_rate="auto",
        )
        val_emb_2d = tsne.fit_transform(val_emb)

        fig, ax = plt.subplots(figsize=(6, 5))
        sc = ax.scatter(
            val_emb_2d[:, 0],
            val_emb_2d[:, 1],
            c=emb_lof_scores,
            cmap="viridis",
            s=20,
        )
        ax.set_title("t-SNE of validation embeddings\ncolor = LOF (embedding space)")
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("LOF score")
        plt.tight_layout()
        tsne_path = os.path.join("figures", "tsne_embeddings_lof.png")
        fig.savefig(tsne_path)
        plt.close(fig)
        if args.verbose_visuals:
            print(
                f"[VIS] Saved t-SNE embedding plot to {tsne_path} "
                "(validation embeddings colored by LOF emb)."
            )

    # 5) Additional JEPA vs baseline visualizations (all days)
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import LocalOutlierFactor
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        import matplotlib.dates as mdates
    except ImportError:
        return

    # 5a) Compute anomaly scores for all daily profiles
    all_indices = list(range(len(dataset)))
    all_errors = compute_prediction_errors(
        encoder=encoder,
        predictor=predictor,
        dataset=dataset,
        indices=all_indices,
        device=device,
    )
    jepa_all = np.zeros(len(dataset), dtype=np.float32)
    for err, _, _, idx in all_errors:
        jepa_all[idx] = err

    X_all = dataset.values.cpu().numpy()

    # Raw-profile detectors fitted on training subset, scored on all days
    lof_raw_all = LocalOutlierFactor(n_neighbors=20, novelty=True)
    lof_raw_all.fit(X_all[train_indices])
    raw_lof_all = -lof_raw_all.score_samples(X_all)

    iso_raw_all = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=0,
    )
    iso_raw_all.fit(X_all[train_indices])
    raw_iso_all = -iso_raw_all.score_samples(X_all)

    # Embedding-space detectors fitted on training subset, scored on all days
    lof_emb_all = LocalOutlierFactor(n_neighbors=20, novelty=True)
    lof_emb_all.fit(embeddings[train_indices])
    emb_lof_all = -lof_emb_all.score_samples(embeddings)

    iso_emb_all = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=0,
    )
    iso_emb_all.fit(embeddings[train_indices])
    emb_iso_all = -iso_emb_all.score_samples(embeddings)

    # 5b) Per-meter anomaly timelines for interesting meters
    interesting_meters = set()
    top_n = 3
    for err, meter_id, date, _ in errors_sorted[:top_n]:
        interesting_meters.add(meter_id)
    for score, meter_id, date, _ in raw_lof_entries[:top_n]:
        interesting_meters.add(meter_id)
    for score, meter_id, date, _ in emb_lof_entries[:top_n]:
        interesting_meters.add(meter_id)
    interesting_meters = list(interesting_meters)[:4]

    for meter_id in interesting_meters:
        idxs = [i for i, (mid, _) in enumerate(dataset.meta) if mid == meter_id]
        if not idxs:
            continue
        idxs.sort(key=lambda i: dataset.meta[i][1])
        dates = [pd.to_datetime(dataset.meta[i][1]) for i in idxs]
        jepa_scores = [jepa_all[i] for i in idxs]
        lof_raw_scores_all = [raw_lof_all[i] for i in idxs]
        iso_raw_scores_all = [raw_iso_all[i] for i in idxs]
        lof_emb_scores_all = [emb_lof_all[i] for i in idxs]
        iso_emb_scores_all = [emb_iso_all[i] for i in idxs]
        daily_energy = [float(dataset.values[i].sum().item()) for i in idxs]

        fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
        ax1, ax2 = axes
        ax1.plot(dates, jepa_scores, label="JEPA err", color="tab:blue")
        ax1.plot(dates, lof_raw_scores_all, label="LOF raw", color="tab:orange", alpha=0.7)
        ax1.plot(dates, lof_emb_scores_all, label="LOF emb", color="tab:green", alpha=0.7)
        ax1.plot(
            dates,
            iso_raw_scores_all,
            label="IF raw",
            color="tab:red",
            alpha=0.5,
            linestyle="--",
        )
        ax1.plot(
            dates,
            iso_emb_scores_all,
            label="IF emb",
            color="tab:purple",
            alpha=0.5,
            linestyle="--",
        )
        ax1.set_ylabel("Anomaly score")
        ax1.set_title(f"Anomaly timeline for meter {meter_id}")
        ax1.legend(fontsize=8)

        ax2.plot(dates, daily_energy, color="tab:gray")
        ax2.set_ylabel("Sum of normalized\nhalf-hour loads")
        ax2.set_xlabel("Date")
        ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        fig.autofmt_xdate(rotation=45)
        plt.tight_layout()
        timeline_path = os.path.join("figures", f"timeline_{meter_id}.png")
        fig.savefig(timeline_path)
        plt.close(fig)

        # Calendar-style heatmap for embedding-space LOF scores
        df = pd.DataFrame(
            {
                "date": [pd.to_datetime(dataset.meta[i][1]) for i in idxs],
                "score": [emb_lof_all[i] for i in idxs],
            }
        )
        df["dow"] = df["date"].dt.weekday
        df["week"] = df["date"].dt.isocalendar().week.astype(int)
        pivot = df.pivot_table(index="week", columns="dow", values="score", aggfunc="mean")
        pivot = pivot.reindex(columns=sorted(pivot.columns))

        fig, ax = plt.subplots(figsize=(7, 4))
        c = ax.imshow(pivot.values, aspect="auto", cmap="magma")
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xticks(np.arange(7))
        ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        ax.set_ylabel("ISO week")
        ax.set_title(f"Calendar heatmap (LOF emb) for {meter_id}")
        fig.colorbar(c, ax=ax, label="LOF emb score")
        plt.tight_layout()
        cal_path = os.path.join("figures", f"calendar_lof_emb_{meter_id}.png")
        fig.savefig(cal_path)
        plt.close(fig)

        if args.verbose_visuals:
            start_date = min(dates).date()
            end_date = max(dates).date()
            print(
                f"[VIS] Meter {meter_id}: timeline ({timeline_path}) and "
                f"calendar heatmap ({cal_path}) over {start_date}–{end_date}."
            )

    # 5c) Detector disagreement map: LOF raw vs LOF emb (validation)
    fig, ax = plt.subplots(figsize=(5, 5))
    sc = ax.scatter(
        raw_lof_scores,
        emb_lof_scores,
        c=latent_errors,
        cmap="viridis",
        s=30,
    )
    ax.set_xlabel("LOF raw (validation)")
    ax.set_ylabel("LOF emb (validation)")
    ax.set_title("Detector disagreement\ncolor = JEPA latent error")
    lims = [
        float(min(raw_lof_scores.min(), emb_lof_scores.min())),
        float(max(raw_lof_scores.max(), emb_lof_scores.max())),
    ]
    ax.plot(lims, lims, "k--", linewidth=1)
    plt.colorbar(sc, ax=ax, label="JEPA latent error")
    plt.tight_layout()
    fig.savefig(os.path.join("figures", "lof_disagreement_scatter.png"))
    plt.close(fig)

    if args.verbose_visuals:
        print(
            "[VIS] Saved lof_disagreement_scatter.png "
            "(LOF raw vs LOF emb colored by JEPA error)."
        )

    # 5d) Clustered daily shapes (JEPA prototypes)
    k = min(6, max(2, len(embeddings) // 50))
    if k >= 2:
        kmeans = KMeans(n_clusters=k, random_state=0, n_init=10)
        cluster_labels = kmeans.fit_predict(embeddings)
        fig, axes = plt.subplots(k, 1, figsize=(8, 2.5 * k), sharex=True)
        if k == 1:
            axes = [axes]
        hours = np.arange(dataset.values.shape[1]) * 0.5
        for ci in range(k):
            ax = axes[ci]
            idxs_c = np.where(cluster_labels == ci)[0]
            if len(idxs_c) == 0:
                continue
            mean_profile = dataset.values[idxs_c].mean(dim=0).cpu().numpy()
            mean_lof_emb = float(emb_lof_all[idxs_c].mean())
            ax.plot(hours, mean_profile, marker="o")
            ax.set_ylabel("norm. kWh/hh")
            ax.set_title(
                f"Cluster {ci} (n={len(idxs_c)}, mean LOF emb={mean_lof_emb:.3f})"
            )
        axes[-1].set_xlabel("Hours since midnight")
        fig.suptitle("JEPA embedding clusters (prototypes)")
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        fig.savefig(os.path.join("figures", "cluster_prototypes.png"))
        plt.close(fig)

        if args.verbose_visuals:
            print(
                f"[VIS] Saved cluster_prototypes.png with k={k} JEPA embedding "
                "clusters and their mean profiles."
            )

    # 5e) Anomaly fingerprints: per-day multi-detector view (validation)
    all_scores_matrix = np.vstack(
        [
            jepa_all,
            raw_lof_all,
            raw_iso_all,
            emb_lof_all,
            emb_iso_all,
        ]
    )
    means = all_scores_matrix.mean(axis=1, keepdims=True)
    stds = all_scores_matrix.std(axis=1, keepdims=True) + 1e-6
    z_all = (all_scores_matrix - means) / stds

    candidate_idxs: List[int] = []
    for _, meter_id, date, idx in errors_sorted[:3]:
        if idx not in candidate_idxs and idx in val_indices:
            candidate_idxs.append(idx)
    for score, meter_id, date, idx in raw_lof_entries[:3]:
        if idx not in candidate_idxs:
            candidate_idxs.append(idx)
    for score, meter_id, date, idx in emb_lof_entries[:3]:
        if idx not in candidate_idxs:
            candidate_idxs.append(idx)

    max_cases = 6
    candidate_idxs = candidate_idxs[:max_cases]
    if candidate_idxs:
        fig, axes = plt.subplots(
            len(candidate_idxs),
            2,
            figsize=(10, 2.8 * len(candidate_idxs)),
            sharex="col",
        )
        if len(candidate_idxs) == 1:
            axes = np.array([axes])
        hours = np.arange(dataset.values.shape[1]) * 0.5
        metric_labels = ["JEPA", "LOF raw", "IF raw", "LOF emb", "IF emb"]
        for row, idx in enumerate(candidate_idxs):
            meter_id, date = dataset.meta[idx]
            profile = dataset.values[idx].cpu().numpy()
            ax_profile = axes[row, 0]
            ax_bar = axes[row, 1]
            ax_profile.plot(hours, profile, marker="o")
            ax_profile.set_ylabel("norm. kWh/hh")
            ax_profile.set_title(f"{meter_id} {date}")

            case_z = z_all[:, idx]
            ax_bar.bar(np.arange(len(metric_labels)), case_z, tick_label=metric_labels)
            ax_bar.set_ylabel("z-score")
            ax_bar.set_ylim(
                min(-1.0, float(case_z.min()) - 0.5),
                max(3.0, float(case_z.max()) + 0.5),
            )
        axes[-1, 0].set_xlabel("Hours since midnight")
        plt.tight_layout()
        fig.savefig(os.path.join("figures", "anomaly_fingerprints.png"))
        plt.close(fig)

        if args.verbose_visuals:
            print(
                "[VIS] Saved anomaly_fingerprints.png "
                "(per-day profile + multi-detector z-score bars)."
            )

    # 6) Neighbourhood swap: raw vs JEPA space for the top JEPA anomaly (validation)
    if errors_sorted:
        top_err, top_mid, top_date, top_idx = errors_sorted[0]
        hours = np.arange(dataset.values.shape[1]) * 0.5
        center_raw = X_all[top_idx]
        center_emb = embeddings[top_idx]

        d_raw = np.linalg.norm(X_all - center_raw, axis=1)
        d_emb = np.linalg.norm(embeddings - center_emb, axis=1)
        k_neigh = min(4, len(X_all) - 1)
        raw_neigh = [i for i in np.argsort(d_raw) if i != top_idx][:k_neigh]
        emb_neigh = [i for i in np.argsort(d_emb) if i != top_idx][:k_neigh]

        rows = 1 + k_neigh
        fig, axes = plt.subplots(rows, 2, figsize=(10, 2.0 * rows), sharex=True)
        if rows == 1:
            axes = np.array([axes])

        # Row 0: the reference anomaly in both spaces
        for col in range(2):
            ax = axes[0, col]
            vals = dataset.values[top_idx].cpu().numpy()
            ax.plot(hours, vals, marker="o")
            ax.set_ylabel("norm. kWh/hh")
        axes[0, 0].set_title(f"Reference day (meter={top_mid}, {top_date})\nRaw space")
        axes[0, 1].set_title("Reference day\nJEPA embedding space")

        # Raw neighbours on the left
        for r, idx in enumerate(raw_neigh, start=1):
            ax = axes[r, 0]
            vals = dataset.values[idx].cpu().numpy()
            mid, d = dataset.meta[idx]
            ax.plot(hours, vals, marker="o")
            ax.set_ylabel("norm. kWh/hh")
            ax.set_title(f"Raw NN {r}: {mid} {d}")

        # Embedding neighbours on the right
        for r, idx in enumerate(emb_neigh, start=1):
            ax = axes[r, 1]
            vals = dataset.values[idx].cpu().numpy()
            mid, d = dataset.meta[idx]
            ax.plot(hours, vals, marker="o")
            ax.set_ylabel("norm. kWh/hh")
            ax.set_title(f"JEPA NN {r}: {mid} {d}")

        axes[-1, 0].set_xlabel("Hours since midnight")
        axes[-1, 1].set_xlabel("Hours since midnight")
        plt.tight_layout()
        fname = f"neighbour_swap_{top_mid}_{top_date}.png"
        neigh_path = os.path.join("figures", fname)
        fig.savefig(neigh_path)
        plt.close(fig)

        if args.verbose_visuals:
            overlap = len(set(raw_neigh) & set(emb_neigh))
            print(
                f"[VIS] Saved neighbour swap figure to {neigh_path} "
                f"(raw vs JEPA nearest neighbours, overlap={overlap})."
            )

    # 7) Embedding trajectory over time for interesting meters
    for meter_id in interesting_meters:
        idxs = [i for i, (mid, _) in enumerate(dataset.meta) if mid == meter_id]
        if len(idxs) < 2:
            continue
        idxs.sort(key=lambda i: dataset.meta[i][1])
        emb_meter = embeddings[idxs]

        pca = PCA(n_components=2)
        coords = pca.fit_transform(emb_meter)
        dates = [pd.to_datetime(dataset.meta[i][1]) for i in idxs]
        scores = [emb_lof_all[i] for i in idxs]

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(coords[:, 0], coords[:, 1], color="lightgray", alpha=0.6)
        sc = ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=scores,
            cmap="viridis",
            s=30,
        )
        ax.set_title(
            f"Embedding trajectory for meter {meter_id}\n"
            "color = LOF emb score, path = time"
        )
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("LOF emb score")
        plt.tight_layout()
        fig.savefig(os.path.join("figures", f"trajectory_embeddings_{meter_id}.png"))
        plt.close(fig)
        if args.verbose_visuals:
            print(
                f"[VIS] Saved embedding trajectory for {meter_id} to "
                f"trajectory_embeddings_{meter_id}.png "
                "(PCA 2D path colored by LOF emb)."
            )

    # 8) Context vs target contrast for anomalies vs normals
    contexts = X_all[:, : dataset.context_steps]
    targets = X_all[:, dataset.context_steps :]
    n_cases = 4
    top_anom_idxs = [idx for _, _, _, idx in errors_sorted[: n_cases // 2]]
    bottom_sorted = sorted(errors, key=lambda x: x[0])
    top_normal_idxs = [idx for _, _, _, idx in bottom_sorted[: n_cases // 2]]
    selected_idxs = top_anom_idxs + top_normal_idxs
    if selected_idxs:
        rows = len(selected_idxs)
        fig, axes = plt.subplots(rows, 1, figsize=(9, 2.5 * rows), sharex=True)
        if rows == 1:
            axes = [axes]
        hours = np.arange(dataset.values.shape[1]) * 0.5
        k_ctx = min(10, len(contexts) - 1)
        for ax, idx in zip(axes, selected_idxs):
            ctx = contexts[idx]
            tgt = targets[idx]
            dists = np.linalg.norm(contexts - ctx, axis=1)
            neigh_idxs = [j for j in np.argsort(dists) if j != idx][:k_ctx]
            if neigh_idxs:
                exp_target = targets[neigh_idxs].mean(axis=0)
            else:
                exp_target = np.zeros_like(tgt)

            full = X_all[idx]
            ctx_steps = dataset.context_steps
            ax.plot(hours[:ctx_steps], full[:ctx_steps], color="tab:blue", label="context")
            ax.plot(
                hours[ctx_steps:],
                full[ctx_steps:],
                color="tab:orange",
                label="actual target",
            )
            ax.plot(
                hours[ctx_steps:],
                exp_target,
                color="tab:red",
                linestyle="--",
                label="expected target (ctx-neighbours)",
            )
            mid, d = dataset.meta[idx]
            ax.set_ylabel("norm. kWh/hh")
            ax.set_title(
                f"{mid} {d} (JEPA err={jepa_all[idx]:.4f})"
            )
        axes[-1].set_xlabel("Hours since midnight")
        axes[0].legend(fontsize=8)
        plt.tight_layout()
        ctx_path = os.path.join("figures", "context_target_contrast.png")
        fig.savefig(ctx_path)
        plt.close(fig)

        if args.verbose_visuals:
            print(
                f"[VIS] Saved context/target contrast figure to {ctx_path} "
                "(JEPA surprises vs expected targets from context-neighbours)."
            )

    # 9) Detector consensus heatmap (validation)
    if len(val_indices) > 0:
        cons_mat = np.vstack(
            [
                latent_errors,
                raw_lof_scores,
                raw_iso_scores,
                emb_lof_scores,
                emb_iso_scores,
            ]
        ).T  # (n_val, 5)
        mean_c = cons_mat.mean(axis=0, keepdims=True)
        std_c = cons_mat.std(axis=0, keepdims=True) + 1e-6
        cons_z = (cons_mat - mean_c) / std_c
        order = np.argsort(-cons_z[:, 0])
        cons_z = cons_z[order]

        fig, ax = plt.subplots(figsize=(5, 6))
        im = ax.imshow(cons_z, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
        ax.set_xticks(np.arange(5))
        ax.set_xticklabels(["JEPA", "LOF raw", "IF raw", "LOF emb", "IF emb"], rotation=45, ha="right")
        ax.set_yticks([])
        ax.set_title("Detector consensus (validation)\nrows sorted by JEPA error")
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("z-score")
        plt.tight_layout()
        cons_path = os.path.join("figures", "detector_consensus_heatmap.png")
        fig.savefig(cons_path)
        plt.close(fig)

        if args.verbose_visuals:
            print(
                f"[VIS] Saved detector consensus heatmap to {cons_path} "
                "(validation rows sorted by JEPA error)."
            )

    # 10) Meter similarity map in JEPA space
    from collections import defaultdict

    meter_to_idxs: dict[str, List[int]] = defaultdict(list)
    for i, (mid, _) in enumerate(dataset.meta):
        meter_to_idxs[mid].append(i)
    meter_ids = sorted(meter_to_idxs.keys())
    if len(meter_ids) >= 2:
        meter_emb_means = []
        meter_anom = []
        for mid in meter_ids:
            idxs = meter_to_idxs[mid]
            emb_mean = embeddings[idxs].mean(axis=0)
            meter_emb_means.append(emb_mean)
            meter_anom.append(float(emb_lof_all[idxs].mean()))
        meter_emb_means = np.stack(meter_emb_means, axis=0)
        meter_anom = np.array(meter_anom)

        pca = PCA(n_components=2)
        coords = pca.fit_transform(meter_emb_means)

        fig, ax = plt.subplots(figsize=(6, 5))
        sc = ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=meter_anom,
            cmap="plasma",
            s=50,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Meter similarity map in JEPA space\ncolor = mean LOF emb score")

        # Optionally annotate top anomalous meters
        top_m = min(5, len(meter_ids))
        top_idx = np.argsort(-meter_anom)[:top_m]
        for j in top_idx:
            ax.text(
                coords[j, 0],
                coords[j, 1],
                meter_ids[j],
                fontsize=7,
                ha="center",
                va="bottom",
            )
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("Mean LOF emb score")
        plt.tight_layout()
        map_path = os.path.join("figures", "meter_similarity_map.png")
        fig.savefig(map_path)
        plt.close(fig)

        if args.verbose_visuals:
            print(
                f"[VIS] Saved meter similarity map to {map_path} "
                "(JEPA meter embeddings colored by mean LOF emb)."
            )


if __name__ == "__main__":
    main()
