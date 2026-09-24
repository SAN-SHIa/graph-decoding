"""Compare dG_all results across experiment batch directories.

Reads every main-*/metrics.csv under each batch directory, aggregates
dG_all by (dataset, graph), and prints/writes a merged table with one
column per batch plus a reference-difference column. Used to check
whether a rerun reproduces a previous batch.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

DATASET_ORDER = ["moon", "circles", "spiral", "swissroll2d", "scurve2d",
                 "clusters", "grid", "ring", "line", "wave", "adult"]


def load_batch(batch_dir):
    frames = []
    for path in sorted(glob.glob(os.path.join(batch_dir, "main-*", "metrics.csv"))):
        try:
            frame = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            continue
        if len(frame):
            frames.append(frame)
    if not frames:
        raise ValueError(f"No populated metrics.csv under {batch_dir}")
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="+", metavar="LABEL=DIR",
                        help="Batch directories to compare; the first is the reference")
    parser.add_argument("--output", default=None, help="Optional CSV output path")
    args = parser.parse_args()

    tables = {}
    for spec in args.batches:
        label, _, directory = spec.partition("=")
        if not directory:
            parser.error(f"Batch specs must be LABEL=DIR, got {spec!r}")
        results = load_batch(directory)
        agg = (results.groupby(["dataset", "graph"])["dG_all"]
               .agg(["mean", "std", "count"]).reset_index())
        agg["label"] = label
        tables[label] = agg

    combined = pd.concat(tables.values(), ignore_index=True)
    mean_table = combined.pivot_table(index=["dataset", "graph"], columns="label",
                                      values="mean")
    count_table = combined.pivot_table(index=["dataset", "graph"], columns="label",
                                       values="count")
    reference = mean_table.columns[0]
    for other in mean_table.columns[1:]:
        mean_table[f"rel_diff_vs_{reference}"] = (
            mean_table[other] - mean_table[reference]).abs() / mean_table[reference]

    order = pd.MultiIndex.from_product([DATASET_ORDER, ["EBALL", "KNN"]],
                                       names=["dataset", "graph"])
    mean_table = mean_table.reindex(order)
    count_table = count_table.reindex(order)

    print("=== mean dG_all per (dataset, graph) ===")
    print(mean_table.round(4).to_string())
    print("\n=== run counts (seeds) per (dataset, graph) ===")
    print(count_table.fillna(0).astype(int).to_string())

    if args.output:
        mean_table.round(6).to_csv(args.output)
        counts_path = args.output.replace(".csv", "_counts.csv")
        count_table.fillna(0).astype(int).to_csv(counts_path)
        print(f"\nSaved: {args.output} and {counts_path}")


if __name__ == "__main__":
    main()
