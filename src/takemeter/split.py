from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def make_stratified_split(frame: pd.DataFrame, seed: int = 201) -> pd.DataFrame:
    train, remainder = train_test_split(
        frame, test_size=0.30, random_state=seed, stratify=frame["final_label"]
    )
    validation, test = train_test_split(
        remainder, test_size=0.50, random_state=seed, stratify=remainder["final_label"]
    )
    assignments = pd.concat(
        [
            train.assign(split="train"),
            validation.assign(split="validation"),
            test.assign(split="test"),
        ]
    )[["id", "final_label", "split"]]
    return assignments.sort_values("id").reset_index(drop=True)


def save_manifest(assignments: pd.DataFrame, path: str | Path, seed: int = 201) -> None:
    payload = {
        "seed": seed,
        "strategy": "stratified 70/15/15",
        "counts": assignments["split"].value_counts().to_dict(),
        "items": assignments.to_dict(orient="records"),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

