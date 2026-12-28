"""Download and check the C-MAPSS training file (FD001). Usage: python examples/engine_cmapss/fetch.py"""
from graph_evt_agent.datasets import fetch

if __name__ == "__main__":
    print(fetch("train_FD001.txt"))
