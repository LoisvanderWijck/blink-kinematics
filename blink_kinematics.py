"""
Blink kinematics from eyelid traces.

Extracts per-blink features from an eyelid-closure trace that is aligned to a
stimulus (t = 0 ms at stimulus onset):

  baseline       median of the trace before stimulus onset
  peak           first peak after onset (scipy.signal.find_peaks), within a search window
  amplitude      peak value - baseline
  start          last moment before the peak where the eyelid was at <= a fraction of the
                 amplitude (default 10%), with linear interpolation between samples
  peak velocity  maximum of the first derivative between start and peak (units per second)
  time-to-peak   peak - start
  in_window      peak falls inside a response window (e.g. 80-180 ms)
  late           peak falls after the response window

Run this file directly to see the method on a synthetic trace.

Author: Lois van der Wijck
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import find_peaks


@dataclass
class BlinkConfig:
    baseline_window: tuple = (-500, 0)   # ms
    peak_search: tuple = (0, 400)        # ms
    response_window: tuple = (80, 180)   # ms
    start_fraction: float = 0.10         # start = 10% of amplitude
    prominence: float = 0.1              # minimum peak prominence


def blink_measures(t_ms, trace, cfg: BlinkConfig = BlinkConfig()) -> Optional[dict]:
    """Return blink features for one trial, or None if no valid blink is found."""
    x = np.asarray(t_ms, float)
    y = np.asarray(trace, float)

    # 1. baseline correction
    base = (x >= cfg.baseline_window[0]) & (x < cfg.baseline_window[1])
    if base.sum() < 5 or np.isnan(y[base]).all():
        return None
    y = y - np.nanmedian(y[base])

    # 2. peak detection: first peak after stimulus onset
    peaks, _ = find_peaks(np.nan_to_num(y, nan=0.0), prominence=cfg.prominence)
    peaks = [p for p in peaks if cfg.peak_search[0] < x[p] <= cfg.peak_search[1]]
    if not peaks:
        return None
    p = peaks[0]
    amp = y[p]
    if not np.isfinite(amp) or amp <= 0:
        return None

    # 3. blink start: walk back from the peak to the threshold crossing
    thr = cfg.start_fraction * amp
    i = p
    while i > 0 and y[i - 1] > thr:
        i -= 1
    if i == 0 or np.isnan(y[i - 1]):
        return None
    t_start = x[i - 1] + (thr - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1])
    if t_start < 0:  # blink started before the stimulus
        return None

    # 4. kinematics on the closing phase (start -> peak)
    seg = slice(i - 1, p + 1)
    velocity = np.gradient(y[seg], x[seg]) * 1000.0  # per second

    peak_ms = float(x[p])
    return dict(
        start_ms=float(t_start),
        peak_ms=peak_ms,
        amplitude=float(amp),
        peak_velocity=float(np.nanmax(velocity)),
        time_to_peak_ms=float(peak_ms - t_start),
        in_window=bool(cfg.response_window[0] <= peak_ms <= cfg.response_window[1]),
        late=bool(peak_ms > cfg.response_window[1]),
    )


def synthetic_trace(peak_ms=120.0, amplitude=0.8, width_ms=35.0, noise=0.02,
                    sample_ms=17.0, seed=0):
    """Synthetic eyelid trace: flat baseline, one blink, plus noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(-500, 600, sample_ms)
    blink = amplitude * np.exp(-0.5 * ((t - peak_ms) / width_ms) ** 2)
    return t, blink + rng.normal(0, noise, t.size)


if __name__ == "__main__":
    for peak in (110, 150, 230):
        t, y = synthetic_trace(peak_ms=peak, seed=peak)
        m = blink_measures(t, y)
        print(f"simulated peak {peak} ms ->", {k: (round(v, 2) if isinstance(v, float) else v)
                                                for k, v in m.items()})
