"""Step 1 — indicators: series, one value per point and unit, in which the event is extreme.

Every function returns arrays ``[point, unit, …]``. A *point* is one frame of ``frame`` samples (for EEG at 128 Hz,
128 samples = 1 s). ``dtype`` sets the storage precision of the result; the default keeps full precision, and a lower
precision reproduces results computed from stored files.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import linalg, signal

from ..onset import _window_statistic
from ..temporal import _dwt_energies
from .signal import as_signal, band_sos, morlet_kernel


def _frames(y: np.ndarray, frame: int) -> tuple[np.ndarray, int]:
    """``[point·channel, sample]`` rows (point-major) and the number of whole points."""
    n_points = y.shape[1] // frame
    rows = y[:, : n_points * frame].reshape(len(y), n_points, frame).transpose(1, 0, 2).reshape(-1, frame)
    return rows, n_points


def wavelet_energy(y: np.ndarray, frame: int, wavelet: str = "db2", levels: int = 6, keep: int = 6,
                   scale: str = "log10", dtype: str = "float64", chunk: int = 300) -> np.ndarray:
    """Energy of the orthonormal DWT details 1 … ``keep`` (finest first) of every channel in every frame.

    ``scale``: ``log10`` (log10 of the absolute energy) or ``relative`` (energies divided by their sum).
    For 128-Hz frames of 128 samples the details are 32–64, 16–32, 8–16, 4–8, 2–4 and 1–2 Hz.
    """
    y = as_signal(y)
    n_points = y.shape[1] // frame
    out = np.zeros((n_points, y.shape[0], keep), dtype)
    for a in range(0, n_points, chunk):
        b = min(n_points, a + chunk)
        rows, _ = _frames(np.asarray(y[:, a * frame: b * frame], dtype=float), frame)
        energies, _ = _dwt_energies(rows.T, wavelet, levels)
        d = np.maximum(energies[:, :keep], 1e-12)
        val = np.log10(d) if scale == "log10" else d / d.sum(1, keepdims=True)
        out[a:b] = val.reshape(b - a, y.shape[0], keep)
    return out


def dfa_window(e: np.ndarray, frame: int, window: int = 4, scales: tuple[int, ...] = (4, 8, 16, 32, 64, 128),
               min_start: int = 0, chunk: int = 300, dtype: str = "float64") -> tuple[np.ndarray, np.ndarray]:
    """Detrended fluctuation analysis in a causal window of ``window`` frames ending at the end of each point.

    ``e`` is the whitened signal (:func:`~graph_evt_agent.tools.signal.ar_innovations`). Returns ``F`` (mean log
    fluctuation over ``scales``) and ``α`` (slope of log F over log scale), ``[point, channel]``; points without a
    whole window starting at or after ``min_start`` are NaN.
    """
    e = np.asarray(e, dtype=float)
    n_points = e.shape[1] // frame
    w = window * frame
    F = np.full((n_points, len(e)), np.nan)
    A = np.full((n_points, len(e)), np.nan)
    views = sliding_window_view(e, w, axis=1)
    for a in range(0, n_points, chunk):
        idx = np.arange(a, min(n_points, a + chunk))
        ends = (idx + 1) * frame
        ok = ends - w >= min_start
        if not ok.any():
            continue
        rows = views[:, ends[ok] - w, :]
        _, alpha, stat = _window_statistic(rows.reshape(-1, w), scales, "fluctuation")
        F[idx[ok]] = stat[:, 0].reshape(len(e), -1).T
        A[idx[ok]] = alpha.reshape(len(e), -1).T
    return F.astype(dtype), A.astype(dtype)


def log_spectrum(x: np.ndarray, frame: int, fs: float, fmin: float = 1.0, fmax: float = 64.0,
                 dtype: str = "float64", chunk: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """log10 power of each frame (mean removed, Hann window) in the bins ``fmin … fmax``: ``[point, channel, bin]``."""
    x = as_signal(x)
    n_points = x.shape[1] // frame
    freqs = np.fft.rfftfreq(frame, 1 / fs)
    band = (freqs >= fmin) & (freqs <= fmax)
    window = np.hanning(frame)
    out = np.zeros((n_points, x.shape[0], int(band.sum())), dtype)
    for a in range(0, n_points, chunk):
        b = min(n_points, a + chunk)
        rows, _ = _frames(np.asarray(x[:, a * frame: b * frame], dtype=float), frame)
        centred = rows - rows.mean(1, keepdims=True)
        power = np.abs(np.fft.rfft(centred * window, axis=1)) ** 2
        out[a:b] = np.log10(power[:, band] + 1e-12).astype(dtype).reshape(b - a, x.shape[0], -1)
    return out, freqs[band]


def rhythm_peak(logspec: np.ndarray, freqs: np.ndarray, bands: dict[str, tuple[float, float]],
                fmin: float = 1.0, fmax: float = 45.0, smooth: int = 5) -> np.ndarray:
    """Prominence of each band's spectral peak: max over the band minus the median over ``fmin … fmax``.

    The log spectrum is first averaged over the last ``smooth`` points (causal). Returns ``[point, channel, band]``.
    """
    sel = (freqs >= fmin) & (freqs <= fmax)
    X = np.asarray(logspec)[:, :, sel].astype(np.float32)
    f = freqs[sel]
    cs = np.cumsum(X, 0, dtype=np.float64)
    sm = cs.copy()
    sm[smooth:] = cs[smooth:] - cs[:-smooth]
    sm /= np.minimum(np.arange(1, len(X) + 1), smooth)[:, None, None]
    med = np.median(sm, 2)
    return np.stack([sm[:, :, (f >= lo) & (f <= hi)].max(2) - med for lo, hi in bands.values()], 2)


def kuramoto_order(x: np.ndarray, fs: float, groups: list[list[int]], freqs: tuple[float, ...] = (11.3,),
                   cycles: float = 6.0, frame: int = 128, decimate: int = 4, low: float = 1.0, high: float = 45.0,
                   order: int = 4, notch: float | None = 50.0, notch_q: float = 30.0,
                   chunk: int | None = None, pad: int = 0, dtype: str = "float64") -> np.ndarray:
    """Kuramoto order parameter ``R(t) = |mean over a group of e^{iφ(t)}|`` of a rhythm, averaged over each point.

    The raw signal ``x`` ``[channel, sample]`` (rate ``fs``) is band-passed, decimated by ``decimate``, and convolved
    with a complex Morlet wavelet at each of ``freqs``; φ is the phase. ``groups`` are lists of channel indices (for
    example the channels of one hemisphere); ``frame`` is the number of decimated samples per point. Chunks of
    ``chunk`` input samples with ``pad`` on both sides. Returns ``[point, group, frequency]``.
    """
    x = as_signal(x)
    n = x.shape[1]
    chunk = n if chunk is None else int(chunk)
    sos = band_sos(fs, low, high, order, notch, notch_q)
    f2 = fs / decimate
    kernels = [morlet_kernel(f, f2, cycles)[None, :] for f in freqs]
    n_points = n // decimate // frame
    R = np.zeros((n_points, len(groups), len(freqs)))
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        pa, pb = max(0, a - pad), min(n, b + pad)
        y = signal.sosfiltfilt(sos, x[:, pa:pb], axis=1)[:, ::decimate]
        core = slice((a - pa) // decimate, (b - pa) // decimate)
        p0, p1 = a // decimate // frame, b // decimate // frame
        for k, w in enumerate(kernels):
            z = signal.fftconvolve(y, w, mode="same", axes=1)
            u = z / np.maximum(np.abs(z), 1e-12)
            for j, cols in enumerate(groups):
                R[p0:p1, j, k] = np.abs(u[cols].mean(0))[core].reshape(p1 - p0, frame).mean(1)
    return R.astype(dtype)


# ---------------------------------------------------------------------------------------------------- covariance
def ledoit_wolf(X: np.ndarray, block_size: int = 1000) -> tuple[np.ndarray, float]:
    """Ledoit–Wolf shrunk covariance of ``X`` (rows = samples, centred on their mean); returns ``(Σ, shrinkage)``.

    The same estimator and arithmetic as ``sklearn.covariance.LedoitWolf``, written in NumPy.
    """
    X = np.asarray(X, dtype=float)
    X = X - X.mean(0)
    n, p = X.shape
    if p == 1:
        return np.atleast_2d((X ** 2).mean()), 0.0
    splits = int(p / block_size)
    X2 = X ** 2
    trace = np.sum(X2, axis=0) / n
    mu = np.sum(trace) / p
    beta_, delta_ = 0.0, 0.0
    tail = slice(block_size * splits, None)
    for i in range(splits):
        rows = slice(block_size * i, block_size * (i + 1))
        for j in range(splits):
            cols = slice(block_size * j, block_size * (j + 1))
            beta_ += np.sum(np.dot(X2.T[rows], X2[:, cols]))
            delta_ += np.sum(np.dot(X.T[rows], X[:, cols]) ** 2)
        beta_ += np.sum(np.dot(X2.T[rows], X2[:, tail]))
        delta_ += np.sum(np.dot(X.T[rows], X[:, tail]) ** 2)
    for j in range(splits):
        cols = slice(block_size * j, block_size * (j + 1))
        beta_ += np.sum(np.dot(X2.T[tail], X2[:, cols]))
        delta_ += np.sum(np.dot(X.T[tail], X[:, cols]) ** 2)
    delta_ += np.sum(np.dot(X.T[tail], X[:, tail]) ** 2)
    delta_ /= n ** 2
    beta_ += np.sum(np.dot(X2.T[tail], X2[:, tail]))
    beta = 1.0 / (p * n) * (beta_ / n - delta_)
    delta = (delta_ - 2.0 * mu * trace.sum() + p * mu ** 2) / p
    beta = min(beta, delta)
    shrinkage = 0.0 if beta == 0 else beta / delta
    emp = np.dot(X.T, X) / n
    m = np.sum(np.trace(emp)) / p
    shrunk = (1.0 - shrinkage) * emp
    shrunk.flat[:: p + 1] += shrinkage * m
    return shrunk, float(shrinkage)


def ledoit_wolf_precision(X: np.ndarray) -> np.ndarray:
    """Pseudo-inverse of the Ledoit–Wolf covariance: a weighted graph of partial correlations between columns."""
    return linalg.pinvh(ledoit_wolf(X)[0], check_finite=False)


def median_fill(X: np.ndarray, rows: np.ndarray | slice) -> np.ndarray:
    """Replace non-finite values by the column median over ``rows``."""
    X = np.array(X, dtype=float)
    med = np.nanmedian(X[rows], 0)
    bad = ~np.isfinite(X)
    X[bad] = np.take(med, np.nonzero(bad)[1])
    return X


def mahalanobis(X: np.ndarray, rows: np.ndarray | slice, contributions: bool = False):
    """Mahalanobis distance of every row of ``X`` from the background ``rows`` (Ledoit–Wolf precision).

    ``d(t)² = (x − μ)ᵀ P (x − μ)`` with μ and P from the background. With ``contributions=True`` also returns the
    per-column terms ``(x − μ) ⊙ P(x − μ)``, which sum to d².
    """
    X = np.asarray(X, dtype=float)
    mu = X[rows].mean(0)
    precision = ledoit_wolf_precision(X[rows] - mu)
    Z = X - mu
    terms = Z * (Z @ precision)
    d = np.sqrt(np.maximum(terms.sum(1), 0))
    return (d, terms) if contributions else d


def common_mode(X: np.ndarray, sign: float = 1.0) -> np.ndarray:
    """Mean over units, times ``sign`` (``sign=-1`` turns returns into losses)."""
    return sign * np.asarray(X, dtype=float).mean(1)
