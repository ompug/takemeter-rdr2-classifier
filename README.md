# TakeMeter: RDR2 Discourse Classifier

TakeMeter classifies opinion-bearing public comments from
`r/reddeadredemption` as `analysis`, `hot_take`, or `reaction`. It includes a
reviewed 240-comment dataset, a deterministic split, a fine-tuned DistilBERT
model pipeline, a Groq zero-shot baseline pipeline, calibration and error
analysis, and a local Gradio interface.

## Taxonomy

- `analysis`: a claim supported by specific game evidence and reasoning.
- `hot_take`: a confident evaluative claim with little or no concrete support.
- `reaction`: a mainly emotional or personal response that does not develop an
  argument.

The dominant discourse function controls the label. Emotional language,
comment length, character names, and words such as "because" are clues rather
than decision rules. The detailed boundaries, authored examples, exclusions,
stress test, and AI-use plan are in [planning.md](planning.md).

## Dataset and annotation

The collection script queried the [PullPush public archive](https://pullpush.io/)
for public `r/reddeadredemption` comments on June 24, 2026. It examined 8,000
records, retained 645 strong opinion candidates, and selected a balanced review
queue spanning 154 threads. Deleted text, short replies, pure questions,
troubleshooting, instructions, quote-only comments, bot text, duplicates, and
weak opinion candidates were excluded.

No usernames are stored. The released fields contain comment IDs, text, public
permalinks, timestamps, proposed/final labels, and review notes.

All 240 proposed labels were reviewed before locking the data:

| Label | Count | Percent |
|---|---:|---:|
| `analysis` | 80 | 33.3% |
| `hot_take` | 80 | 33.3% |
| `reaction` | 80 | 33.3% |

Three documented boundary decisions include:

- A preference for John over Arthur was labeled `analysis` because the writer
  separated personal preference from quality and connected the preference to
  playing RDR1 first.
- A horse-name comment was labeled `analysis` because it explained how a facial
  stripe motivated the name, despite ending with an affectionate reaction.
- A sale prediction was labeled `analysis` because it inferred a future sale
  from a monthly historical pattern, despite its emotional opening.

The blinded 30-item second-rater sheet is ready, but no inter-annotator
reliability result is claimed because an independent second annotation has not
been supplied.

## Locked split

`data/locked/split_manifest.json` fixes seed 201 and a stratified 70/15/15 split:

| Split | Total | Per class |
|---|---:|---:|
| Train | 168 | 56 |
| Validation | 36 | 12 |
| Test | 36 | 12 |

The manifest is shared by DistilBERT and Groq so their test IDs cannot drift.
The majority-class test accuracy is 0.333 because the test set is balanced.

## Models

### DistilBERT

The local model uses `distilbert-base-uncased`, maximum length 256, 3 epochs,
learning rate `2e-5`, batch size 8, gradient accumulation 2, weight decay 0.01,
and seed 201. The best checkpoint is selected only by validation macro-F1.

Validation macro-F1 by epoch was:

| Epoch | Macro-F1 |
|---:|---:|
| 1 | 0.473 |
| 2 | 0.439 |
| 3 | 0.447 |

Epoch 1 was therefore selected. The locked test set was evaluated after
checkpoint selection.

### Groq zero-shot baseline

The baseline targets Groq's supported `llama-3.3-70b-versatile` model. It uses
definitions but no labeled demonstrations, requires an exact label, retries a
malformed response once, and retains every raw response.

Exact system prompt:

```text
Classify one r/reddeadredemption comment by its dominant discourse function.
Labels:
analysis: a claim supported by specific game evidence and reasoning.
hot_take: a confident evaluative claim with little or no concrete support.
reaction: a primarily emotional or personal response that does not develop an argument.
Return exactly one label: analysis, hot_take, or reaction. No punctuation or explanation.
```

The baseline completed all 36 locked test items with zero parsing failures. Raw
responses and predictions are saved in `artifacts/groq_predictions.csv`.

## DistilBERT results

| Metric | DistilBERT | Groq | Target |
|---|---:|---:|---:|
| Accuracy | 0.583 | 0.500 | 0.700 |
| Macro-F1 | 0.549 | 0.459 | 0.700 |
| Analysis F1 | 0.710 | 0.522 | 0.600 |
| Hot-take F1 | 0.538 | 0.250 | 0.600 |
| Reaction F1 | 0.400 | 0.606 | 0.600 |
| Majority accuracy | 0.333 | 0.333 | Meaningfully lower |

DistilBERT beats majority-class accuracy by 0.250 and Groq by 0.167.
DistilBERT also leads Groq by 0.083 accuracy and 0.090 macro-F1. Neither model
meets the overall success thresholds. Groq meets the reaction F1 threshold but
performs poorly on `hot_take`; DistilBERT meets the analysis threshold but
performs poorly on `reaction`.

Confusion matrix (rows are true labels, columns are predictions):

| True \ Predicted | analysis | hot_take | reaction |
|---|---:|---:|---:|
| analysis | 11 | 1 | 0 |
| hot_take | 5 | 7 | 0 |
| reaction | 3 | 6 | 3 |

The model strongly favors `analysis` and `hot_take`; it predicts `reaction`
only three times. All 36 top probabilities lie between 0.30 and 0.40. Expected
calibration error is 0.230, indicating substantial underconfidence.

![Confusion matrix](artifacts/confusion_matrix.png)

![Reliability diagram](artifacts/reliability_diagram.png)

Groq confusion matrix:

| True \ Predicted | analysis | hot_take | reaction |
|---|---:|---:|---:|
| analysis | 6 | 1 | 5 |
| hot_take | 4 | 2 | 6 |
| reaction | 1 | 1 | 10 |

Groq has the opposite bias from DistilBERT: it recognizes reactions well but
predicts only four hot takes, correctly identifying two. For example, it treats
"Can't for the life of me get this to work..." as a reaction rather than the
annotated unsupported evaluation, and treats a detailed but evaluative
prequel argument as analysis. This shows that zero-shot definitions alone did
not reliably separate developed evidence from confident evaluation.

## Error and shortcut analysis

Three inspected errors:

1. A comment beginning "I hate seeing my white Arabian named Daisy..." was
   labeled `reaction` but predicted `hot_take`. The model recognized negative
   evaluation but did not learn that attachment to a personal horse is mainly
   emotional.
2. "RDR2 perfected video game graphics..." was labeled `hot_take` but predicted
   `analysis`. A game-specific claim appears to have been mistaken for evidence
   even though it contains no developed support.
3. A detailed rabbit-hunting-location response was labeled `reaction` but
   predicted `analysis`. Its length, location details, and concrete gameplay
   terms resemble evidence-heavy analysis.

Quantified patterns on the 36-item test set:

- Accuracy was 0.706 when an evidence marker was present versus 0.474 without
  one.
- Accuracy was 0.308 when a reaction marker was present versus 0.739 without
  one, showing that emotional phrases alone were not learned reliably.
- Accuracy was 0.818 when a character name appeared versus 0.480 without one.
- The two sarcasm-marker examples are too few to support a general conclusion.

These patterns suggest shortcuts around concrete evidence words and character
names. Comment length and game detail can also push personal experiences toward
`analysis`. Because the test set is small, these are diagnostic observations,
not broad causal claims.

## Sample interface classifications

The local interface was checked with three authored examples:

| Text summary | Expected | Predicted | Confidence |
|---|---|---|---:|
| Dutch's refinery abandonment demonstrates control | analysis | hot_take | 0.346 |
| The epilogue is boring and should be shorter | hot_take | hot_take | 0.366 |
| I cried when Arthur thanked his horse | reaction | hot_take | 0.364 |

This includes one correct example and two known errors, making the current model
limitations visible rather than hiding them.

## Reproduce the project

Python 3.11 is recommended.

```bash
uv python install 3.11
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e '.[dev,baseline,train,app]'

python scripts/validate_data.py data/review/comments_for_review.csv --require-final
pytest -q
python scripts/train.py
MPLBACKEND=Agg python scripts/evaluate.py
python app.py
```

Run the Groq baseline after setting the key in the shell, never in source:

```bash
export GROQ_API_KEY='your-key'
python scripts/run_groq_baseline.py
```

The trained model directory is intentionally Git-ignored because its
`model.safetensors` file is approximately 268 MB. Running `scripts/train.py`
recreates it in `artifacts/model/`.

## Generated artifacts

- `artifacts/evaluation_results.json`
- `artifacts/distilbert_predictions.csv`
- `artifacts/error_analysis.csv`
- `artifacts/confusion_matrix.png`
- `artifacts/reliability_diagram.png`
- `artifacts/groq_predictions.csv` and `artifacts/groq_metrics.json` after the
  baseline run

## AI usage and specification reflection

AI assisted with taxonomy stress cases, transparent pre-label heuristics,
collection/filtering code, model-training code, test generation, and candidate
error patterns. Human review remained required for every final label. Suggested
error patterns were checked against saved test predictions before inclusion.
No independent annotation, Groq result, or metric is claimed unless it was
actually produced.

The locked split and test discipline worked as intended: the saved DistilBERT
and Groq test-ID lists match exactly. The main unmet specification is model
quality. The 240 examples are enough for a reproducible comparison but not
enough for either model to separate all boundary cases reliably. A stronger
follow-up would add independently reviewed boundary examples, measure
agreement, and improve reaction/hot-take coverage before changing
hyperparameters.

## Demo outline (3–5 minutes)

1. Explain the three discourse labels and one boundary example.
2. Show the reviewed distribution, privacy fields, and locked split.
3. Compare majority, Groq, and DistilBERT metrics.
4. Explain the confusion matrix, reaction failure, and calibration diagram.
5. Run the three prepared Gradio examples, including known mistakes.
6. Close with the small-data and inter-annotator-reliability limitations.
