#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from takemeter.data import load_review_csv
from takemeter.split import make_stratified_split, save_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/review/comments_for_review.csv")
    parser.add_argument("--output", default="data/locked/split_manifest.json")
    parser.add_argument("--seed", type=int, default=201)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if Path(args.output).exists() and not args.force:
        raise SystemExit(f"{args.output} already exists; use --force to replace it intentionally")
    frame = load_review_csv(args.input, require_final=True)
    assignments = make_stratified_split(frame, seed=args.seed)
    save_manifest(assignments, args.output, args.seed)
    print(assignments.groupby(["split", "final_label"]).size())


if __name__ == "__main__":
    main()
