"""Download and check the S&P 500 prices and the GICS sectors. Usage: python examples/market_sp500/fetch.py"""
from graph_evt_agent.datasets import fetch

if __name__ == "__main__":
    for name in ("all_stocks_5yr.csv", "constituents_financials_2018-02-08.csv"):
        print(fetch(name))
