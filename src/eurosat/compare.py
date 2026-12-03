"""Collect metrics.json from every run into one Markdown table for the README.

    python -m eurosat.compare runs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv=None):
    runs = Path((argv or sys.argv[1:] or ["runs"])[0])
    rows = []
    for m in sorted(runs.glob("*/metrics.json")):
        d = json.loads(m.read_text())
        hist = json.loads((m.parent / "history.json").read_text())
        secs = sum(h["seconds"] for h in hist)
        rows.append(f"| `{m.parent.name}` | {100 * d['test_accuracy']:.2f}% | {d['macro_f1']:.4f} | "
                    f"{len(hist)} | {secs / 60:.1f} min |")
    table = "| Run | Test accuracy | Macro-F1 | Epochs | Train time |\n|---|---|---|---|---|\n" + "\n".join(rows)
    print(table)
    (runs / "summary.md").write_text(table + "\n")


if __name__ == "__main__":
    main()
