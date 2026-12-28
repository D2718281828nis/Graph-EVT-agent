"""Reproduction of the three worked examples against examples/*/expected.json (needs the data; skipped without it).

Run with ``pytest -m data``. The data is taken from verified local copies only (no download in tests).
"""
import json
from pathlib import Path

import pytest

from graph_evt_agent import datasets as D
from graph_evt_agent import worked_examples as WE

ROOT = Path(__file__).resolve().parents[1] / "examples"
pytestmark = pytest.mark.data


def have(*names):
    try:
        for n in names:
            D.fetch(n, download=False)
    except FileNotFoundError:
        return False
    return True


def check(result, name):
    rows = WE.compare(result, json.loads((ROOT / name / "expected.json").read_text()))
    bad = [r for r in rows if not r["ok"]]
    assert not bad, bad


@pytest.mark.skipif(not have("all_stocks_5yr.csv", "constituents_financials_2018-02-08.csv"), reason="no S&P 500 data")
def test_market_reproduces():
    check(WE.market(), "market_sp500")


@pytest.mark.skipif(not have("siena/PN13/PN13-3.edf", "siena/PN13/Seizures-list-PN13.txt"), reason="no Siena PN13-3")
def test_brain_reproduces():
    check(WE.brain(), "brain_siena")


@pytest.mark.skipif(not have("train_FD001.txt"), reason="no C-MAPSS FD001")
def test_engine_reproduces():
    check(WE.engine(), "engine_cmapss")
