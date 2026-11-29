"""Aggregate the per-instance summaries of a run into the small, versioned tables.

    python scripts/aggregate_results.py results/main
    -> results/main/aggregate/by_seed.csv, results/main/aggregate/table.csv

See cfqd/aggregate.py for what each table holds.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfqd.aggregate import write  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="folder of a run, with a summary/ subfolder (e.g. results/main)")
    for name, path in write(ap.parse_args().run_dir).items():
        print(f"{name}: {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
