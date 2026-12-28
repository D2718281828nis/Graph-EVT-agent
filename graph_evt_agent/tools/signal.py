"""Signal preparation: zero-phase band-pass with a notch, decimation, AR(p) whitening, EDF reading.

All functions work on ``[channel, sample]`` arrays. Long records are filtered in chunks with padding on both sides
(``chunk`` and ``pad`` in input samples); the padding keeps the filter transients out of each chunk's core, and the
chunk length is a parameter so that a result can be reproduced exactly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal


def band_sos(fs: float, low: float = 1.0, high: float = 45.0, order: int = 4,
             notch: float | None = 50.0, notch_q: float = 30.0) -> np.ndarray:
    """Second-order sections of a Butterworth band-pass (``order``) followed by an IIR notch at ``notch`` Hz."""
    sos = signal.butter(order, (low, high), btype="band", fs=fs, output="sos")
    if notch is not None:
        b, a = signal.iirnotch(notch, notch_q, fs=fs)
        sos = np.vstack([sos, signal.tf2sos(b, a)])
    return sos


def bandpass_decimate(x: np.ndarray, fs: float, *, low: float = 1.0, high: float = 45.0, order: int = 4,
                      notch: float | None = 50.0, notch_q: float = 30.0, decimate: int = 1,
                      chunk: int | None = None, pad: int = 0) -> np.ndarray:
    """Zero-phase band-pass + notch of every channel, then every ``decimate``-th sample.

    The record is processed in chunks of ``chunk`` input samples, each read with ``pad`` samples on both sides;
    ``chunk=None`` filters the whole record at once. ``chunk`` and ``pad`` must be multiples of ``decimate``.
    """
    x = as_signal(x)
    if x.ndim != 2:
        raise ValueError("x must be [channel, sample]")
    n = x.shape[1]
    chunk = n if chunk is None else int(chunk)
    if chunk % decimate or pad % decimate:
        raise ValueError("chunk and pad must be multiples of decimate")
    sos = band_sos(fs, low, high, order, notch, notch_q)
    parts = []
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        pa, pb = max(0, a - pad), min(n, b + pad)
        y = signal.sosfiltfilt(sos, x[:, pa:pb], axis=1)
        parts.append(y[:, a - pa:b - pa:decimate])
    return np.hstack(parts)


def ar_fit(x: np.ndarray, order: int) -> np.ndarray:
    """Least-squares AR(``order``) with intercept per channel: ``x[t] = φ0 + Σ φi x[t−i]``; rows ``[φ0, φ1 … φp]``."""
    coefs = []
    for v in np.asarray(x, dtype=float):
        design = np.column_stack([np.ones(len(v) - order)] + [v[order - i: len(v) - i] for i in range(1, order + 1)])
        coefs.append(np.linalg.lstsq(design, v[order:], rcond=None)[0])
    return np.array(coefs)


def ar_innovations(x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """One-step prediction errors of the AR model ``coef`` (from :func:`ar_fit`); the first ``p`` samples are 0."""
    x = np.asarray(x, dtype=float)
    p = coef.shape[1] - 1
    e = np.empty_like(x)
    for c in range(len(x)):
        e[c] = signal.lfilter(np.r_[1.0, -coef[c, 1:]], [1.0], x[c]) - coef[c, 0]
    e[:, :p] = 0.0
    return e


def morlet_kernel(freq: float, fs: float, cycles: float = 6.0) -> np.ndarray:
    """Complex Morlet wavelet of ``cycles`` cycles at ``freq`` Hz, support ±4 sd, normalised to unit L1 norm."""
    sd = cycles / (2 * np.pi * freq)
    t = np.arange(-4 * sd, 4 * sd, 1 / fs)
    w = np.exp(2j * np.pi * freq * t) * np.exp(-t ** 2 / (2 * sd ** 2))
    return w / np.abs(w).sum()


# ---------------------------------------------------------------------------------------------------- EDF
def edf_header(path: str | Path) -> dict:
    """Header of an EDF/EDF+ file: labels, samples per record, gain and offset (physical = gain·digital + offset)."""
    with open(path, "rb") as f:
        h = f.read(256)
        header_bytes = int(h[184:192])
        n_records, duration, ns = int(h[236:244]), float(h[244:252]), int(h[252:256])
        f.seek(0)
        raw = f.read(header_bytes)

    def field(offset: int, width: int) -> list[str]:
        return [raw[256 + offset + i * width: 256 + offset + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]

    o = 0
    labels = field(o, 16)
    o += 16 * ns + 80 * ns
    units = field(o, 8)
    o += 8 * ns
    pmin = np.array(field(o, 8), float)
    o += 8 * ns
    pmax = np.array(field(o, 8), float)
    o += 8 * ns
    dmin = np.array(field(o, 8), float)
    o += 8 * ns
    dmax = np.array(field(o, 8), float)
    o += 8 * ns + 80 * ns
    spr = np.array(field(o, 8), int)
    gain = (pmax - pmin) / (dmax - dmin)
    return {"header_bytes": header_bytes, "n_records": n_records, "record_seconds": duration, "labels": labels,
            "units": units, "samples_per_record": spr, "gain": gain, "offset": pmin - gain * dmin}


class EDFRecord:
    """Memory-mapped EDF with equal sampling on every signal; :meth:`read` returns physical values."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.header = h = edf_header(path)
        spr = h["samples_per_record"]
        if len(set(spr)) != 1:
            raise ValueError("signals with different sampling rates are not supported")
        self.samples_per_record = int(spr[0])
        self.fs = self.samples_per_record / h["record_seconds"]
        self.n_records = h["n_records"]
        self._mm = np.memmap(path, dtype="<i2", mode="r", offset=h["header_bytes"],
                             shape=(h["n_records"], int(spr.sum())))

    @property
    def labels(self) -> list[str]:
        return self.header["labels"]

    def eeg_names(self) -> list[str]:
        """Names of the ``EEG …`` signals without the prefix; FP1/FP2 written as Fp1/Fp2."""
        out = []
        for label in self.labels:
            if label.upper().startswith("EEG "):
                name = label.split(" ", 1)[1].strip()
                out.append({"FP1": "Fp1", "FP2": "Fp2"}.get(name.upper(), name))
        return out

    def index(self, names: list[str]) -> list[int]:
        eeg = [i for i, label in enumerate(self.labels) if label.upper().startswith("EEG ")]
        return [eeg[self.eeg_names().index(n)] for n in names]

    def signal(self, names: list[str]) -> LazySignal:
        """The named channels as a lazy ``[channel, sample]`` array: samples are read only when sliced."""
        return LazySignal(self, list(names))

    def read(self, names: list[str], start: int = 0, stop: int | None = None) -> np.ndarray:
        """Physical values ``[channel, sample]`` of records ``start … stop`` of the named EEG channels."""
        stop = self.n_records if stop is None else stop
        idx = self.index(names)
        k = self.samples_per_record
        block = np.asarray(self._mm[start:stop]).reshape(stop - start, -1, k)[:, idx, :]
        x = block.transpose(1, 0, 2).reshape(len(idx), -1).astype(np.float64)
        return x * self.header["gain"][idx][:, None] + self.header["offset"][idx][:, None]


class LazySignal:
    """``[channel, sample]`` view of EDF channels; ``x[:, a:b]`` reads only the records that cover ``a … b``."""

    def __init__(self, record: EDFRecord, names: list[str]):
        self.record, self.names = record, names
        self.fs = record.fs
        self.shape = (len(names), record.n_records * record.samples_per_record)
        self.ndim = 2

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key):
        rows, cols = key if isinstance(key, tuple) else (key, slice(None))
        start, stop, step = cols.indices(self.shape[1])
        k = self.record.samples_per_record
        r0, r1 = start // k, -(-stop // k)
        x = self.record.read(self.names, r0, r1)[:, start - r0 * k: stop - r0 * k: step]
        return x[rows]


def as_signal(x):
    """A NumPy array, or a lazy signal left lazy (it is sliced chunk by chunk)."""
    return x if isinstance(x, LazySignal) else np.asarray(x, dtype=float)
