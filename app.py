from __future__ import annotations

import os

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from takemeter import LABELS

MODEL_PATH = os.getenv("TAKEMETER_MODEL", "artifacts/model")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device).eval()


def classify(text: str) -> tuple[str, float, dict[str, float]]:
    text = text.strip()
    if not text:
        raise gr.Error("Enter a comment.")
    encoded = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=256
    ).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(**encoded).logits, dim=-1)[0].cpu().tolist()
    scores = {label: float(probabilities[index]) for index, label in enumerate(LABELS)}
    label = max(scores, key=scores.get)
    return label, scores[label], scores


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=6, label="RDR2 comment"),
    outputs=[
        gr.Textbox(label="Predicted label"),
        gr.Number(label="Top confidence"),
        gr.Label(label="Class probabilities"),
    ],
    title="TakeMeter",
    description="Classifies an RDR2 comment as analysis, hot_take, or reaction.",
)

if __name__ == "__main__":
    demo.launch()

