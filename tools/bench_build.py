"""Estimate how long a full dataset build will take.

Renders a sample of the real sources and extrapolates, so you know whether to
start a build now or after recording more data.

Usage:
    python tools/bench_build.py [--sources 400]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.runtime import configure_threads  # noqa: E402

configure_threads(1)

from data_generator.dataset_builder import DatasetBuilder  # noqa: E402
from data_store import ClipRepository  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=int, default=400)
    parser.add_argument("--serial", action="store_true", help="Force a single worker")
    args = parser.parse_args()

    repo = ClipRepository("data/live/metadata.db")
    builder = DatasetBuilder("config.yaml", repo=repo)
    if args.serial:
        builder.workers = 1

    sources = builder.collect_sources()
    total = sum(s.count for s in sources)
    positives = sum(s.count for s in sources if s.label == 1)

    print(f"sources    : {len(sources):,}")
    print(f"samples    : {total:,}  "
          f"({positives:,} positive / {total - positives:,} negative "
          f"= {(total - positives) / max(positives, 1):.2f}:1)")
    print(f"workers    : {builder.workers}")

    sample = sources[: args.sources]
    sample_total = sum(s.count for s in sample)
    print(f"\nrendering {len(sample):,} sources ({sample_total:,} samples)...")

    start = time.perf_counter()
    stats = builder.build_split("_bench", sample)
    elapsed = time.perf_counter() - start

    per_sample = elapsed / max(stats["total"], 1)
    print(f"  {stats['total']:,} samples in {elapsed:.1f}s "
          f"= {per_sample * 1000:.2f} ms/sample")
    print(f"\nfull build estimate: {per_sample * total / 60:.1f} minutes")

    for name in ("X__bench.npy", "y__bench.npy"):
        (builder.processed_dir / name).unlink(missing_ok=True)
    repo.close()


if __name__ == "__main__":
    main()
