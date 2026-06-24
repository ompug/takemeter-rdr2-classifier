#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from takemeter import ID2LABEL, LABEL2ID
from takemeter.data import load_review_csv


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_partitions(csv_path: str, manifest_path: str) -> dict[str, pd.DataFrame]:
    frame = load_review_csv(csv_path, require_final=True)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    assignments = pd.DataFrame(manifest["items"])
    frame["id"] = frame["id"].astype(str)
    assignments["id"] = assignments["id"].astype(str)
    merged = frame.merge(assignments[["id", "split"]], on="id", how="inner", validate="one_to_one")
    if len(merged) != len(frame):
        raise ValueError("Manifest IDs do not exactly match reviewed data")
    return {name: part.copy() for name, part in merged.groupby("split")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/review/comments_for_review.csv")
    parser.add_argument("--manifest", default="data/locked/split_manifest.json")
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--output", default="artifacts/model")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=201)
    args = parser.parse_args()
    seed_everything(args.seed)
    parts = load_partitions(args.input, args.manifest)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def to_dataset(frame: pd.DataFrame) -> Dataset:
        compact = frame[["id", "text", "final_label"]].copy()
        compact["label"] = compact["final_label"].map(LABEL2ID)
        dataset = Dataset.from_pandas(compact[["id", "text", "label"]], preserve_index=False)
        return dataset.map(
            lambda batch: tokenizer(
                batch["text"], truncation=True, max_length=args.max_length
            ),
            batched=True,
        )

    train_dataset = to_dataset(parts["train"])
    validation_dataset = to_dataset(parts["validation"])
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=3,
        label2id=LABEL2ID,
        id2label=ID2LABEL,
    )

    def compute_metrics(eval_prediction) -> dict[str, float]:
        predictions = np.argmax(eval_prediction.predictions, axis=1)
        return {
            "macro_f1": float(
                f1_score(eval_prediction.label_ids, predictions, average="macro")
            )
        }

    output = Path(args.output)
    checkpoint_dir = output.parent / "checkpoints"
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        weight_decay=args.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=args.seed,
        data_seed=args.seed,
        fp16=torch.cuda.is_available(),
        report_to=[],
        save_total_limit=2,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    output.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))
    (output / "training_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2) + "\n", encoding="utf-8"
    )
    (output / "run_config.json").write_text(
        json.dumps(vars(args), indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved best validation checkpoint to {output}")


if __name__ == "__main__":
    main()

