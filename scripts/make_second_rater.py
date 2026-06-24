#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from takemeter.data import load_review_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/review/comments_for_review.csv")
    parser.add_argument("--output", default="data/review/second_rater_blinded.csv")
    parser.add_argument("--size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=201)
    args = parser.parse_args()
    frame = load_review_csv(args.input)
    blinded = frame.sample(args.size, random_state=args.seed)[["id", "text"]].copy()
    blinded["second_rater_label"] = ""
    blinded["second_rater_notes"] = ""
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    blinded.to_csv(args.output, index=False)
    print(f"Wrote {len(blinded)} blinded rows to {args.output}")


if __name__ == "__main__":
    main()

