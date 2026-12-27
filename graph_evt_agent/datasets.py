"""Public datasets of the three worked examples: download once, check the checksum, load as arrays.

Files go to ``$GRAPH_EVT_DATA`` (default ``~/.cache/graph_evt_agent``). A file already present in a sibling
``../dissertation-calculations/data`` copy (or in any folder listed in ``$GRAPH_EVT_DATA_EXTRA``, separated by
``:``) with the right checksum is used in place. Nothing here needs more than NumPy and the standard library.

| name | source | checksum |
|---|---|---|
| ``train_FD001.txt``, ``train_FD003.txt`` | NASA C-MAPSS (DOI 10.5281/zenodo.15346912), byte copies on GitHub | MD5 |
| ``all_stocks_5yr.csv`` | Kaggle camnugent/sandp500, byte copies on GitHub | MD5 |
| ``constituents_financials_2018-02-08.csv`` | datasets/s-and-p-500-companies-financials @ c9f83a9 | MD5 |
| ``siena/PN13/PN13-3.edf`` and the seizure list | PhysioNet siena-scalp-eeg 1.0.0 (CC BY 4.0) | SHA-256 |
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
import shutil
import ssl
import urllib.request
from pathlib import Path

import numpy as np

RAW = "https://raw.githubusercontent.com"
PHYSIONET = "https://physionet.org/files/siena-scalp-eeg/1.0.0"
FILES = {
    "train_FD001.txt": {"md5": "259f340bac32ce6fa8894815600fa757", "sibling": "CMAPSSData/train_FD001.txt", "urls": [
        f"{RAW}/LahiruJayasinghe/RUL-Net/165933e9b370cb64703132b65e52ae4a4db7b29e/CMAPSSData/train_FD001.txt",
        f"{RAW}/hankroark/Turbofan-Engine-Degradation/ffde9492639af9c02ef6ab6607f8029dc8302591/CMAPSSData/train_FD001.txt",
        f"{RAW}/AndreaPi/Analysis-of-NASA-Turbofan-Degradation-Data/ed6ad87adcf94a302f9a12fd9282c98e0ecb5556/data/train_FD001.txt"]},
    "train_FD003.txt": {"md5": "81298e81977a53aa268ad500ac42b2d7", "sibling": "CMAPSSData/train_FD003.txt", "urls": [
        f"{RAW}/LahiruJayasinghe/RUL-Net/165933e9b370cb64703132b65e52ae4a4db7b29e/CMAPSSData/train_FD003.txt",
        f"{RAW}/hankroark/Turbofan-Engine-Degradation/ffde9492639af9c02ef6ab6607f8029dc8302591/CMAPSSData/train_FD003.txt"]},
    "all_stocks_5yr.csv": {"md5": "6d2f3f2529cf6d8b443c8f4beee5638b", "sibling": "all_stocks_5yr.csv", "urls": [
        f"{RAW}/plotly/datasets/0c447c47b757ad74edecab31f0d72f849d2e67c2/all_stocks_5yr.csv",
        f"{RAW}/rishabhzn200/Stock-Data-Visualization-Using-Bokeh/66665f3c5920a9c6051225aa88958b4ad188ccba/all_stocks_5yr.csv",
        f"{RAW}/MainakRepositor/Datasets/f20fd12b065e2aa8d4ee436e984d275655b2de50/all_stocks_5yr.csv"]},
    "constituents_financials_2018-02-08.csv": {"md5": "8e571d9a5791c6355cd5ef8455d56920",
                                               "sibling": "constituents_financials_2018-02-08.csv", "urls": [
        f"{RAW}/datasets/s-and-p-500-companies-financials/c9f83a9cdf04f59b060538b8d510c108d565781e/data/constituents-financials.csv"]},
    "siena/PN13/PN13-3.edf": {"sha256": "820faa1f2874adbeac565d9543d0b36214354c3b0bf52cae767b6ef2042b2b4f",
                              "sibling": "siena/PN13/PN13-3.edf", "urls": [f"{PHYSIONET}/PN13/PN13-3.edf"]},
    "siena/PN13/Seizures-list-PN13.txt": {"sha256": "79ca08c9974920281f32d306dc31eb7e5883a66a59e47a2a0c0b5e12343d5cd0",
                                          "sibling": "siena/PN13/Seizures-list-PN13.txt",
                                          "urls": [f"{PHYSIONET}/PN13/Seizures-list-PN13.txt"]},
}


def data_dir() -> Path:
    return Path(os.environ.get("GRAPH_EVT_DATA", Path.home() / ".cache" / "graph_evt_agent"))


def _search_dirs() -> list[Path]:
    extra = [Path(p) for p in os.environ.get("GRAPH_EVT_DATA_EXTRA", "").split(":") if p]
    here = Path(__file__).resolve().parents[1]
    return extra + [here.parent / "dissertation-calculations" / "data", Path.cwd() / "data"]


def checksum(path: Path, kind: str) -> str:
    h = hashlib.new(kind)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _ok(path: Path, spec: dict) -> bool:
    kind = "sha256" if "sha256" in spec else "md5"
    return path.is_file() and checksum(path, kind) == spec[kind]


def fetch(name: str, download: bool = True) -> Path:
    """Path of a verified copy of ``name`` (see :data:`FILES`); downloads it if no verified copy exists."""
    spec = FILES[name]
    target = data_dir() / name
    if _ok(target, spec):
        return target
    for d in _search_dirs():
        cand = d / spec["sibling"]
        if _ok(cand, spec):
            return cand
    if not download:
        raise FileNotFoundError(f"{name}: no verified copy in {data_dir()} or {[str(d) for d in _search_dirs()]}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    for url in spec["urls"]:
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "graph-evt-agent"})
            with urllib.request.urlopen(req, context=context, timeout=300) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        except OSError:
            continue
        if _ok(tmp, spec):
            tmp.replace(target)
            return target
        tmp.unlink(missing_ok=True)
    raise RuntimeError(f"{name}: no mirror gave a file with the expected checksum")


def checksums(names: list[str]) -> dict[str, str]:
    """``{name: checksum}`` of the verified copies, for the run's provenance."""
    out = {}
    for n in names:
        spec = FILES[n]
        kind = "sha256" if "sha256" in spec else "md5"
        out[n] = f"{kind}:{spec[kind]}"
    return out


# ---------------------------------------------------------------------------------------------------- engine
CMAPSS_COLUMNS = ["unit", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]


def load_cmapss(fd: str = "FD001", sensors: tuple[str, ...] | None = None) -> dict[int, np.ndarray]:
    """C-MAPSS training set: ``{engine: [cycle, sensor]}`` (all 26 columns, or the named sensors)."""
    data = np.loadtxt(fetch(f"train_{fd}.txt"))
    cols = [CMAPSS_COLUMNS.index(s) for s in sensors] if sensors else list(range(data.shape[1]))
    return {int(u): data[data[:, 0] == u][:, cols] for u in np.unique(data[:, 0])}


# ---------------------------------------------------------------------------------------------------- market
def load_sp500() -> dict:
    """S&P 500 daily log returns of the stocks with a full history, 2013-02-08 … 2018-02-07.

    Returns ``{"dates", "tickers", "R" [day, stock], "sectors", "fixes"}``. Returns with |R| > 0.5 (corporate actions,
    one price error) are replaced by the intraday return log(close / open) of the same day.
    """
    close: dict[str, dict[str, float]] = {}
    opens: dict[str, dict[str, float]] = {}
    with open(fetch("all_stocks_5yr.csv"), newline="") as f:
        for row in csv.DictReader(f):
            name = row["Name"]
            close.setdefault(name, {})[row["date"]] = float(row["close"]) if row["close"] else np.nan
            opens.setdefault(name, {})[row["date"]] = float(row["open"]) if row["open"] else np.nan
    dates = sorted({d for v in close.values() for d in v})
    tickers = sorted(n for n, v in close.items() if len(v) == len(dates) and all(np.isfinite(list(v.values()))))
    P = np.array([[close[t][d] for t in tickers] for d in dates])
    O = np.array([[opens[t].get(d, np.nan) for t in tickers] for d in dates])
    R = np.diff(np.log(P), axis=0)
    intra = np.log(P / O)[1:]
    bad = np.abs(R) > 0.5
    fixes = [(dates[i + 1], tickers[j]) for i, j in zip(*np.where(bad))]
    R = np.where(bad, intra, R)
    sector = {}
    with open(fetch("constituents_financials_2018-02-08.csv"), newline="") as f:
        for row in csv.DictReader(f):
            sector[row["Symbol"]] = row["Sector"]
    return {"dates": dates[1:], "tickers": tickers, "R": R, "sectors": [sector.get(t, "") for t in tickers], "fixes": fixes}


# ---------------------------------------------------------------------------------------------------- brain
SIENA_PN13_CHANNELS = ["Fp1", "F3", "C3", "P3", "O1", "F7", "T3", "T5", "Fc1", "Fc5", "Cp1", "Cp5", "F4", "P4", "O2",
                       "F8", "T4", "T6", "Fc6", "Cp2", "Cp6", "F10", "Fp2"]
"""PN13 channels kept by the cohort's channel check (background only: flat seconds, 50 Hz share, sd ratio)."""

_CLOCK = re.compile(r"(\d{1,2})[.:](\d{2})[.:](\d{2})")


def _clock(text: str) -> int | None:
    m = _CLOCK.search(re.sub(r"(?<=\d) (?=\d)", "", text))
    return None if m is None else int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def siena_seizures(patient: str = "PN13") -> list[dict]:
    """Seizures of a Siena patient from its ``Seizures-list``: file, onset and end in seconds from the file start.

    Seconds are counted from the start time in the EDF header (bytes 176–184), across midnight. Written for the
    regular list format (one ``File name`` per seizure); irregular lists of other patients need a manual check.
    """
    text = fetch(f"siena/{patient}/Seizures-list-{patient}.txt").read_text(encoding="latin-1")
    out = []
    for block in re.split(r"(?im)^\s*seizure\s*n\s*(?=\d)", text)[1:]:
        lines = [line.strip() for line in block.splitlines()]
        file = next((line.split(":", 1)[1].strip() for line in lines if line.lower().startswith("file name")), None)
        start = next((_clock(line.split(":", 1)[1]) for line in lines if line.lower().startswith("seizure start")), None)
        end = next((_clock(line.split(":", 1)[1]) for line in lines if line.lower().startswith("seizure end")), None)
        out.append({"n": int(re.match(r"\d+", lines[0]).group(0)), "file": file, "start_clock": start, "end_clock": end})
    for s in out:
        key = f"siena/{patient}/{s['file']}"
        if key in FILES:
            with open(fetch(key), "rb") as f:
                head = f.read(192)
            t0 = _clock(head[176:184].decode("latin-1"))
            s["onset"], s["end"] = (s["start_clock"] - t0) % 86400, (s["end_clock"] - t0) % 86400
    return out


def siena_record(name: str = "PN13-3"):
    """The EDF record ``name`` of the Siena database as a memory-mapped :class:`~graph_evt_agent.tools.signal.EDFRecord`."""
    from .tools.signal import EDFRecord
    patient = name.split("-")[0]
    return EDFRecord(fetch(f"siena/{patient}/{name}.edf"))
