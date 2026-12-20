"""Causal feature extraction shared by training and the monitoring API."""
import numpy as np
import pandas as pd

from .data import SENSORS, STEP

WINDOW = 6
HISTORY = 60
STATS = ("mean", "range", "slope_per_second", "coverage")
CONTEXT = ("relative_std", "relative_shift", "relative_step", "reversal_rate")
LAGS = tuple(f"lag_{lag}" for lag in reversed(range(WINDOW)))
FEATURES = [f"{s}:{stat}" for s in SENSORS for stat in STATS + CONTEXT]
SEQUENCE = [f"{s}:{lag}" for s in SENSORS for lag in LAGS]
MASKS = [f"{name}_observed" for name in SEQUENCE]


def context_features(frame):
    """Use only consecutive samples and compute identical stats across API batches."""
    elapsed = pd.Series(frame.index // STEP, index=frame.index)
    blocks = elapsed.diff().ne(1).cumsum().to_numpy()
    result = {}
    for sensor in SENSORS:
        values = frame[sensor].to_numpy(dtype=float)
        # Prefix padding allows short windows after startup or a telemetry gap.
        padded = np.pad(values, (HISTORY - 1, 0), constant_values=np.nan)
        windows = np.lib.stride_tricks.sliding_window_view(padded, HISTORY)
        block_ids = np.pad(blocks, (HISTORY - 1, 0), constant_values=-1)
        recent = np.lib.stride_tricks.sliding_window_view(block_ids, HISTORY)
        values_in_block = np.where(recent == blocks[:, None], windows, np.nan)
        count = np.isfinite(values_in_block).sum(axis=1)
        mean = np.nansum(values_in_block, axis=1) / np.maximum(count, 1)
        scale = np.maximum(np.abs(mean), 1e-8)
        variance = np.nansum((values_in_block - mean[:, None]) ** 2, axis=1) / np.maximum(count, 1)
        delta = np.diff(values_in_block, axis=1)
        pairs = np.isfinite(delta).sum(axis=1)
        turns = delta[:, 1:] * delta[:, :-1]
        triples = np.isfinite(turns).sum(axis=1)
        result[f"{sensor}:relative_std"] = np.where(count >= 3, np.sqrt(variance) / scale, np.nan)
        result[f"{sensor}:relative_shift"] = np.where(count >= 3, (values - mean) / scale, np.nan)
        movement = np.nansum(np.abs(delta), axis=1) / np.maximum(pairs, 1)
        result[f"{sensor}:relative_step"] = np.where(pairs >= 2, movement / scale, np.nan)
        rate = (turns < 0).sum(axis=1) / np.maximum(triples, 1)
        result[f"{sensor}:reversal_rate"] = np.where(triples >= 1, rate, np.nan)
    return pd.DataFrame(result, index=frame.index)


def window_features(frame):
    """Return only scorable window endpoints. A missing time bin breaks the window."""
    frame = frame.loc[~pd.Index(frame.index // STEP).duplicated(), list(SENSORS)]
    if len(frame) < WINDOW:
        return pd.DataFrame(columns=FEATURES + SEQUENCE + MASKS, dtype=float)
    values = frame.to_numpy(dtype=float)
    windows = np.lib.stride_tricks.sliding_window_view(values, WINDOW, axis=0)
    times = np.lib.stride_tricks.sliding_window_view(frame.index.to_numpy(), WINDOW)
    finite = np.isfinite(windows)
    count = finite.sum(axis=-1)
    clean = np.where(finite, windows, 0.0)
    denom = np.maximum(count, 1)
    mean = clean.sum(axis=-1) / denom
    upper = np.where(finite, windows, -np.inf).max(axis=-1)
    lower = np.where(finite, windows, np.inf).min(axis=-1)
    # Center time inside each window so large Unix timestamps do not affect slopes.
    elapsed = (times - times[:, :1])[:, None, :]
    dt = elapsed - (elapsed * finite).sum(axis=-1, keepdims=True) / denom[..., None]
    ss = (dt ** 2 * finite).sum(axis=-1)
    slope = np.divide((dt * (clean - mean[..., None]) * finite).sum(axis=-1), ss,
                      out=np.full_like(mean, np.nan), where=ss > 0)
    result = np.stack([np.where(count > 0, mean, np.nan),
                       np.where(count > 1, upper - lower, np.nan),
                       slope, count / WINDOW], axis=-1)
    complete = (times[:, -1] // STEP - times[:, 0] // STEP == WINDOW - 1)
    usable = complete & finite[:, :, -1].any(axis=1) & (count >= 2).any(axis=1)
    index = times[usable, -1]
    base_columns = [f"{s}:{stat}" for s in SENSORS for stat in STATS]
    summary = pd.DataFrame(result.reshape(len(times), -1)[usable], index=index, columns=base_columns)
    context = context_features(frame).reindex(index)
    seq = pd.DataFrame(windows[usable].reshape(len(index), len(SEQUENCE)), index=index, columns=SEQUENCE)
    observed = seq.notna().astype(float)
    observed.columns = MASKS
    return pd.concat([summary, context, seq, observed], axis=1)[FEATURES + SEQUENCE + MASKS]
