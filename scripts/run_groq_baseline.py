#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
from groq import Groq

from takemeter import LABELS
from takemeter.data import load_review_csv
from takemeter.metrics import classification_metrics, write_json

SYSTEM_PROMPT = """Classify one r/reddeadredemption comment by its dominant discourse function.
Labels:
analysis: a claim supported by specific game evidence and reasoning.
hot_take: a confident evaluative claim with little or no concrete support.
reaction: a primarily emotional or personal response that does not develop an argument.
Return exactly one label: analysis, hot_take, or reaction. No punctuation or explanation."""


def load_test(input_csv: str, manifest_path: str) -> pd.DataFrame:
    frame = load_review_csv(input_csv, require_final=True)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    test_ids = {item["id"] for item in manifest["items"] if item["split"] == "test"}
    return frame[frame["id"].astype(str).isin(test_ids)].copy()


def classify(client: Groq, model: str, text: str) -> tuple[str, list[str], bool]:
    raw_responses: list[str] = []
    for attempt in range(2):
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=8,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
        )
        raw = (response.choices[0].message.content or "").strip()
        raw_responses.append(raw)
        parsed = raw.lower()
        if parsed in LABELS:
            return parsed, raw_responses, False
        if attempt == 0:
            time.sleep(0.25)
    return "", raw_responses, True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/review/comments_for_review.csv")
    parser.add_argument("--manifest", default="data/locked/split_manifest.json")
    parser.add_argument("--model", default="llama-3.3-70b-versatile")
    parser.add_argument("--predictions", default="artifacts/groq_predictions.csv")
    parser.add_argument("--metrics", default="artifacts/groq_metrics.json")
    args = parser.parse_args()
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is not set")
    test = load_test(args.input, args.manifest)
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    records = []
    for row in test.itertuples(index=False):
        prediction, raw, failed = classify(client, args.model, row.text)
        records.append(
            {
                "id": row.id,
                "text": row.text,
                "true_label": row.final_label,
                "predicted_label": prediction,
                "raw_responses": json.dumps(raw),
                "parse_failure": failed,
            }
        )
    output = pd.DataFrame(records)
    Path(args.predictions).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.predictions, index=False)
    valid = output[~output["parse_failure"]]
    metrics = classification_metrics(
        valid["true_label"].tolist(), valid["predicted_label"].tolist()
    )
    metrics.update(
        {
            "model": args.model,
            "prompt": SYSTEM_PROMPT,
            "test_ids": test["id"].astype(str).tolist(),
            "parse_failures": int(output["parse_failure"].sum()),
        }
    )
    write_json(metrics, args.metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

