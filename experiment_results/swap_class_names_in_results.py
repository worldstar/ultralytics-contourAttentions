#!/usr/bin/env python3
"""Swap mislabeled optic_disc/optic_cup keys in *_result.json files.

The dataset YAML and the per-class metric keys ``optic_disc_*`` / ``optic_cup_*``
were swapped relative to anatomical reality (the cup is contained inside the
disc; in the annotations class 0 boxes lie inside class 1 boxes for
1331/1334 images, so class 0 is the cup and class 1 is the disc).

This script swaps the four affected keys in-place for every JSON in the
glob ``experiment_results/*_result.json`` that contains at least one of
them. It is idempotent: it writes ``"_class_names_swapped": true`` on first
pass and skips any file that already carries the marker.

Files that do not contain any of the four target keys (e.g. legacy result
files using the ``Disc_*`` / ``Cup_*`` schema) are NOT modified -- those use
a different key vocabulary and are explicitly out of scope per the spec.

Run:
    python3 experiment_results/swap_class_names_in_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent

# The four keys the user specified, plus the disc/cup pairing.
SWAPS = [
    ("optic_disc_AP50", "optic_cup_AP50"),
    ("optic_disc_AP50-95", "optic_cup_AP50-95"),
]
TARGET_KEYS = {k for pair in SWAPS for k in pair}
MARKER = "_class_names_swapped"


def swap_one(path: Path) -> str:
    """Swap class-name keys for one file. Returns a status string."""
    with path.open() as fh:
        data = json.load(fh)

    if not isinstance(data, dict):
        return "skipped-not-dict"

    if data.get(MARKER) is True:
        return "already-swapped"

    if not (TARGET_KEYS & data.keys()):
        return "no-target-keys"

    # Pop both members of each pair, then reinsert under swapped names.
    new_data = dict(data)  # preserves remaining ordering for json
    for a, b in SWAPS:
        has_a = a in new_data
        has_b = b in new_data
        if has_a and has_b:
            new_data[a], new_data[b] = new_data[b], new_data[a]
        elif has_a:
            new_data[b] = new_data.pop(a)
        elif has_b:
            new_data[a] = new_data.pop(b)
        # else: neither present, nothing to do for this pair

    new_data[MARKER] = True

    with path.open("w") as fh:
        json.dump(new_data, fh, indent=2)
        fh.write("\n")
    return "swapped"


def main() -> None:
    files = sorted(RESULTS_DIR.glob("*_result.json"))
    counts = {"swapped": 0, "already-swapped": 0,
              "no-target-keys": 0, "skipped-not-dict": 0}
    for fp in files:
        status = swap_one(fp)
        counts[status] = counts.get(status, 0) + 1

    total = sum(counts.values())
    print(f"Glob matched   : {total} files")
    for k in ("swapped", "already-swapped", "no-target-keys", "skipped-not-dict"):
        print(f"  {k:<20}: {counts.get(k, 0)}")


if __name__ == "__main__":
    main()
