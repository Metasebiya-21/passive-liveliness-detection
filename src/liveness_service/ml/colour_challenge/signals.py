"""Signal processing for the colour challenge.

The idea: the phone screen lights the face. When the screen turns blue, a real face close to it gets a little
bluer, a few tens of ms later (camera + display latency). We compare HOW the face colour moves over time
(observed) with how the screen colour moved (expected).

Conventions used by every function here:
- times are milliseconds relative to the start of the recording (video t=0), as float arrays;
- colour traces are (N, 3) float arrays, columns R, G, B;
- "chromaticity" means colour with brightness removed: each channel divided by R+G+B, so rows sum to 1.

chromaticity, expected_signal, best_lag_correlation and step_match_rate are covered by tests/test_colour_signals.py.
"""
from dataclasses import dataclass

import numpy as np
from scipy.signal import correlate, correlation_lags

from liveness_service.enums import CheckOutcome


@dataclass(frozen=True)
class ShownStep:
    """One colour as it was actually on screen."""
    shown_at_ms: float       # relative to recording start (from the display log)
    rgb: tuple[int, int, int]


@dataclass(frozen=True)
class VerifierConfig:
    resample_hz: int
    max_lag_ms: int
    step_window_ms: int
    min_face_frame_ratio: float
    min_response_amplitude: float
    pass_min_correlation: float
    pass_min_step_match: float
    pass_min_face_bg_ratio: float


# ---------------------------------------------------------------------------------------------------------
def chromaticity(rgb):
    """Convert mean RGB per frame to chromaticity (brightness removed).

    rgb: (N, 3) array of mean R, G, B per frame (any scale, e.g. 0..255). May contain NaN rows (no face).
    Returns (N, 3): each row divided by its own sum, so every valid row sums to 1.
    Rows that are NaN, or whose sum is 0 (pure black, no light), must come out as NaN rows.

    Why: a face getting brighter overall (someone turned on a lamp) must not look like a colour change.
    """
    rgb = np.asarray(rgb, float)
    total = rgb.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = rgb / total
    out[~(total[:, 0] > 0)] = np.nan   # also catches NaN totals
    return out


def expected_signal(t_ms, shown):
    """What the face 'should' look like: the screen's chromaticity at each time in t_ms.

    t_ms: (M,) sample times. shown: list of ShownStep sorted by shown_at_ms.
    Returns (M, 3): for each t, the chromaticity of the last step with shown_at_ms <= t
    (a step function that holds each colour until the next one). Before the first step: NaN.

    Reuse chromaticity() for the step colours.
    """
    t_ms = np.asarray(t_ms, float)
    starts = np.array([s.shown_at_ms for s in shown], float)
    colours = chromaticity(np.array([s.rgb for s in shown], float))
    idx = np.searchsorted(starts, t_ms, side="right") - 1   # last step that started at or before t
    out = np.full((len(t_ms), 3), np.nan)
    out[idx >= 0] = colours[idx[idx >= 0]]
    return out


def best_lag_correlation(observed, expected, rate_hz, max_lag_ms):
    """Find how late the face follows the screen, and how well.

    observed, expected: (N, 3) chromaticity on the same uniform time grid (rate_hz samples per second, no NaN).
    Search lags from 0 to max_lag_ms, where lag L means observed[n + L] lines up with expected[n]
    (the face reacts AFTER the screen changes).
    Returns (lag_ms, correlation): the lag with the highest correlation, and that correlation, in [-1, 1].

    Use scipy.signal.correlate(..., method="fft") per channel. Standardise each channel first (subtract the
    mean, divide by the std) so the result is a correlation coefficient, not a raw dot product; skip channels
    whose std is 0; average the per-channel correlations at each lag.
    """
    n = len(observed)
    max_lag = int(round(max_lag_ms * rate_hz / 1000))
    lags = correlation_lags(n, n, mode="full")
    keep = (lags >= 0) & (lags <= max_lag)
    total, used = np.zeros(int(keep.sum())), 0
    for c in range(observed.shape[1]):
        o, e = observed[:, c], expected[:, c]
        if o.std() == 0 or e.std() == 0:
            continue
        o, e = (o - o.mean()) / o.std(), (e - e.mean()) / e.std()
        # full[k] at lag L = sum_n o[n + L] * e[n]; divide by the overlap to get a correlation coefficient
        total += correlate(o, e, mode="full", method="fft")[keep] / (n - lags[keep])
        used += 1
    if used == 0:
        return 0.0, 0.0
    total /= used
    best = int(np.argmax(total))
    return best * 1000 / rate_hz, float(total[best])


def step_match_rate(t_ms, observed, shown, lag_ms, window_ms):
    """Share of colour changes the face actually followed.

    t_ms: (N,) frame times; observed: (N, 3) face chromaticity (may contain NaN rows); shown: list of ShownStep;
    lag_ms: the lag found by best_lag_correlation; window_ms: how much time to average on each side.
    For every change (step i >= 1, at shown[i].shown_at_ms + lag_ms):
      - delta_observed = mean(observed in the window after the change) - mean(observed in the window before)
      - delta_expected = chromaticity(shown[i].rgb) - chromaticity(shown[i-1].rgb)
      - it matches if the two deltas point the same way: their dot product is > 0.
    Skip changes where either window has no valid frames. Returns matches / changes checked (0.0 if none).
    """
    valid = ~np.isnan(observed).any(axis=1)
    colours = chromaticity(np.array([s.rgb for s in shown], float))
    checked = matched = 0
    for i in range(1, len(shown)):
        at = shown[i].shown_at_ms + lag_ms
        before = valid & (t_ms >= at - window_ms) & (t_ms < at)
        after = valid & (t_ms >= at) & (t_ms < at + window_ms)
        if not before.any() or not after.any():
            continue
        delta_observed = observed[after].mean(axis=0) - observed[before].mean(axis=0)
        checked += 1
        matched += float(np.dot(delta_observed, colours[i] - colours[i - 1])) > 0
    return matched / checked if checked else 0.0


# ---------------------------------------------------------------------------------------------------------
# implemented

def resample(t_ms, values, grid_ms):
    """Linear interpolation of (N, 3) values (NaN rows dropped) onto the uniform grid_ms."""
    valid = ~np.isnan(values).any(axis=1)
    return np.column_stack([np.interp(grid_ms, t_ms[valid], values[valid, c]) for c in range(values.shape[1])])


def response_amplitude(chroma):
    """How much the colour moves at all: mean over channels of the std over time (NaN rows ignored)."""
    return float(np.nanmean(np.nanstd(chroma, axis=0)))


def snr_from_correlation(correlation):
    """Share of variance explained by the screen vs the rest: r² / (1 - r²)."""
    r2 = min(max(correlation, 0.0) ** 2, 0.999999)
    return r2 / (1 - r2)


def decide(scores, config):
    """pass / fail / inconclusive from the scores (dict built by verifier.verify_traces)."""
    if scores["face_frame_ratio"] < config.min_face_frame_ratio:
        return CheckOutcome.INCONCLUSIVE   # face mostly not visible: ask again rather than call it a spoof
    if scores["face_amplitude"] < config.min_response_amplitude:
        return CheckOutcome.INCONCLUSIVE   # too little colour movement to judge (e.g. bright ambient light)
    if (scores["correlation"] >= config.pass_min_correlation
            and scores["step_match_rate"] >= config.pass_min_step_match
            and scores["face_bg_ratio"] >= config.pass_min_face_bg_ratio):
        return CheckOutcome.PASS
    return CheckOutcome.FAIL
