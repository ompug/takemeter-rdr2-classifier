#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from takemeter import LABELS
from takemeter.data import load_review_csv
from takemeter.metrics import (
    classification_metrics,
    expected_calibration_error,
    write_json,
)
from takemeter.taxonomy import marker_flags


def load_test(csv_path: str, manifest_path: str) -> pd.DataFrame:
    frame = load_review_csv(csv_path, require_final=True)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    test_ids = {str(item["id"]) for item in manifest["items"] if item["split"] == "test"}
    return frame[frame["id"].astype(str).isin(test_ids)].copy()


def predict(model_path: str, texts: list[str], batch_size: int = 16) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            chunks.append(torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy())
    return np.concatenate(chunks)


def plot_confusion(matrix: list[list[int]], path: Path) -> None:
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_reliability(bins: list[dict], path: Path) -> None:
    active = [item for item in bins if item["count"]]
    plt.figure(figsize=(5.5, 4.5))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    plt.plot(
        [item["mean_confidence"] for item in active],
        [item["accuracy"] for item in active],
        marker="o",
        label="DistilBERT",
    )
    plt.xlabel("Mean confidence")
    plt.ylabel("Accuracy")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/review/comments_for_review.csv")
    parser.add_argument("--manifest", default="data/locked/split_manifest.json")
    parser.add_argument("--model", default="artifacts/model")
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    test = load_test(args.input, args.manifest)
    probabilities = predict(args.model, test["text"].tolist())
    indices = probabilities.argmax(axis=1)
    predictions = [LABELS[index] for index in indices]
    confidence = probabilities.max(axis=1)
    correct = np.array(predictions) == test["final_label"].to_numpy()
    metrics = classification_metrics(test["final_label"].tolist(), predictions)
    ece, bins = expected_calibration_error(confidence, correct)
    metrics.update(
        {
            "model": args.model,
            "test_ids": test["id"].astype(str).tolist(),
            "ece": ece,
            "calibration_bins": bins,
        }
    )
    write_json(metrics, output_dir / "evaluation_results.json")

    prediction_frame = pd.DataFrame(
        {
            "id": test["id"],
            "text": test["text"],
            "true_label": test["final_label"],
            "predicted_label": predictions,
            "confidence": confidence,
            **{f"prob_{label}": probabilities[:, i] for i, label in enumerate(LABELS)},
        }
    )
    flags = prediction_frame["text"].map(marker_flags).apply(pd.Series).reset_index(drop=True)
    prediction_frame = pd.concat(
        [prediction_frame.reset_index(drop=True), flags],
        axis=1,
    )
    prediction_frame["word_count"] = prediction_frame["text"].str.split().str.len()
    prediction_frame["correct"] = correct
    prediction_frame.to_csv(output_dir / "distilbert_predictions.csv", index=False)
    grouped = (
        prediction_frame.groupby(
            ["true_label", "predicted_label", "has_sarcasm_marker", "has_evidence_marker"],
            dropna=False,
        )
        .agg(
            count=("id", "size"),
            accuracy=("correct", "mean"),
            mean_confidence=("confidence", "mean"),
            mean_word_count=("word_count", "mean"),
        )
        .reset_index()
    )
    grouped.to_csv(output_dir / "error_analysis.csv", index=False)
    plot_confusion(metrics["confusion_matrix"], output_dir / "confusion_matrix.png")
    plot_reliability(bins, output_dir / "reliability_diagram.png")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
