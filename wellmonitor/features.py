"""The same causal sampling and window transform for training and inference."""
import numpy as np
import pandas as pd

from .data import SENSORS, STEP

WINDOW = 6
STATS = ("mean", "range", "slope_per_second", "coverage")
FEATURES = [f"{sensor}:{stat}" for sensor in SENSORS for stat in STATS]


def window_features(frame):
    """Return only scorable window endpoints. A missing time bin breaks the window."""
    frame = frame.loc[~pd.Index(frame.index // STEP).duplicated(), list(SENSORS)]
    if len(frame) < WINDOW:
        return pd.DataFrame(columns=FEATURES, dtype=float)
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
    return pd.DataFrame(result.reshape(len(times), -1)[usable], index=times[usable, -1], columns=FEATURES)
