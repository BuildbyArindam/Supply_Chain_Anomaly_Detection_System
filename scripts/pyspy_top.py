"""Top-N hotspots from a py-spy ``--format raw`` (collapsed stacks) file (Day 25).

Reports, for each function, its *own* time (top of the stack) and its *total* time (anywhere in
the stack), as shares of all samples.

    python scripts/pyspy_top.py reports/pyspy_api.collapsed --top 10
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path


def parse_collapsed(lines: Iterable[str]) -> tuple[Counter[str], Counter[str], int]:
    """Return (own-sample counts, total-sample counts, all samples) per frame."""
    own: Counter[str] = Counter()
    total: Counter[str] = Counter()
    samples = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        stack, _, count_text = line.rpartition(" ")
        if not count_text.isdigit() or not stack:
            continue
        count = int(count_text)
        frames = stack.split(";")
        samples += count
        own[frames[-1]] += count
        for frame in set(frames):
            total[frame] += count
    return own, total, samples


def top_table(path: Path, top: int) -> str:
    """Markdown table of the ``top`` functions by own time."""
    own, total, samples = parse_collapsed(path.read_text(encoding="utf-8").splitlines())
    if not samples:
        return "no samples"
    rows = ["| # | Function | Own % | Total % |", "|---|---|---|---|"]
    for rank, (frame, count) in enumerate(own.most_common(top), 1):
        own_pct, total_pct = 100 * count / samples, 100 * total[frame] / samples
        rows.append(f"| {rank} | `{frame}` | {own_pct:.1f} | {total_pct:.1f} |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args(argv)
    if not args.path.is_file():
        print(f"error: {args.path} not found", file=sys.stderr)
        return 2
    print(top_table(args.path, args.top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
