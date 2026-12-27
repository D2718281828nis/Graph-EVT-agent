"""Shared by the example scripts: write the result, compare it with expected.json, print the table."""
import json
import sys
from pathlib import Path

from graph_evt_agent.worked_examples import compare, public


def finish(result: dict, here: Path) -> int:
    out = here / "results"
    out.mkdir(exist_ok=True)
    (out / "result.json").write_text(json.dumps(public(result), indent=1, default=str))
    rows = compare(result, json.loads((here / "expected.json").read_text()))
    (out / "check.json").write_text(json.dumps(rows, indent=1, default=str))
    width = max(len(r["key"]) for r in rows)
    for r in rows:
        exp, got = json.dumps(r["expected"], default=str), json.dumps(r["reproduced"], default=str)
        print(f"{'ok ' if r['ok'] else 'DIFF'} {r['key']:<{width}}  expected {exp[:60]:<60}  reproduced {got[:60]}")
    bad = [r for r in rows if not r["ok"]]
    print(f"\n{len(rows) - len(bad)} of {len(rows)} numbers reproduced; results in {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit("run one of examples/*/run.py")
