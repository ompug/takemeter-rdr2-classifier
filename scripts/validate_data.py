#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import pandas as pd

from takemeter.data import validate_review_frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--require-final", action="store_true")
    args = parser.parse_args()
    frame = pd.read_csv(args.csv, keep_default_na=False)
    errors = validate_review_frame(frame, require_final=args.require_final)
    report = {
        "rows": len(frame),
        "unique_ids": int(frame["id"].nunique()) if "id" in frame else 0,
        "proposed_distribution": (
            frame["proposed_label"].value_counts().to_dict()
            if "proposed_label" in frame
            else {}
        ),
        "final_distribution": (
            frame.loc[frame["final_label"] != "", "final_label"].value_counts().to_dict()
            if "final_label" in frame
            else {}
        ),
        "errors": errors,
        "valid": not errors,
    }
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()

