#!/usr/bin/env python3
from __future__ import annotations

import argparse

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from takemeter import LABELS
from takemeter.data import load_review_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", default="data/review/comments_for_review.csv")
    parser.add_argument("--second-rater", default="data/review/second_rater_blinded.csv")
    args = parser.parse_args()
    review = load_review_csv(args.review, require_final=True)
    second = pd.read_csv(args.second_rater, keep_default_na=False)
    if len(second) < 30:
        raise SystemExit("At least 30 independently labeled rows are required")
    invalid = set(second["second_rater_label"]) - set(LABELS)
    if invalid:
        raise SystemExit(f"Missing or invalid second-rater labels: {sorted(invalid)}")
    merged = second.merge(review[["id", "final_label"]], on="id", validate="one_to_one")
    kappa = cohen_kappa_score(merged["final_label"], merged["second_rater_label"], labels=LABELS)
    print(f"Cohen's kappa: {kappa:.4f}")
    print(pd.crosstab(merged["final_label"], merged["second_rater_label"]))


if __name__ == "__main__":
    main()

