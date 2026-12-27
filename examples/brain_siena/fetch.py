"""Download and check one Siena record (PN13-3.edf, 577 MB) and the patient's seizure list from PhysioNet.

Usage: python examples/brain_siena/fetch.py
"""
from graph_evt_agent.datasets import fetch

if __name__ == "__main__":
    for name in ("siena/PN13/Seizures-list-PN13.txt", "siena/PN13/PN13-3.edf"):
        print(fetch(name))
