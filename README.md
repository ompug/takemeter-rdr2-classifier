# TakeMeter: RDR2 Discourse Classifier

TakeMeter classifies public, opinion-bearing `r/reddeadredemption` comments as
`analysis`, `hot_take`, or `reaction`. The project is currently at the mandatory
human-review checkpoint: collection and tooling are ready, but no model metrics
are claimed because `final_label` is intentionally blank.

## Label taxonomy

- `analysis`: a claim supported by specific game evidence and reasoning.
- `hot_take`: a confident evaluative claim with little or no concrete support.
- `reaction`: a mainly emotional or personal response without a developed
  argument.

The full boundaries, examples, exclusions, edge cases, stress test, metrics,
and AI-use rules are in [planning.md](planning.md).

## Data and privacy

`data/review/comments_for_review.csv` contains 240 public comment candidates
from 154 varied Reddit threads, collected on June 24, 2026 through the
[PullPush public archive](https://pullpush.io/).
The sheet retains comment IDs, text, public permalinks, and timestamps. It does
not retain usernames. Proposed labels are transparent heuristic suggestions,
not ground truth.

Review every row:

1. Read `planning.md`.
2. Set `final_label` to exactly `analysis`, `hot_take`, or `reaction`.
3. Change `needs_review` to `False`.
4. Use `notes` to explain difficult decisions. Prefix at least three genuine
   boundary-case notes with `difficult:` so validation can confirm them.
5. Do not edit `id` or `source_url`.

Then validate:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,baseline,train,app]'
python scripts/validate_data.py data/review/comments_for_review.csv --require-final
```

The current host default is Python 3.14; use Python 3.11 as required for the
training environment and dependency compatibility.

## Reproducible workflow

Collection can be recreated (it depends on archive availability):

```bash
PYTHONPATH=src python scripts/collect_comments.py --pages 40
PYTHONPATH=src python scripts/make_second_rater.py
```

After human review:

```bash
python scripts/make_split.py
GROQ_API_KEY=... python scripts/run_groq_baseline.py
python scripts/train.py
python scripts/evaluate.py
python app.py
```

The Groq zero-shot baseline uses
`llama-3.3-70b-versatile`, listed as a production model in the
[official Groq model documentation](https://console.groq.com/docs/models).
The exact zero-shot prompt is the `SYSTEM_PROMPT` constant in
`scripts/run_groq_baseline.py`; it contains definitions but no demonstrations,
requires one exact label, retries malformed output once, and retains raw
responses.

The local training defaults are DistilBERT, 3 epochs, learning rate `2e-5`,
maximum length 256, batch size 8, gradient accumulation 2, weight decay 0.01,
and seed 201. The best checkpoint is selected by validation macro-F1. A locked
stratified 70/15/15 manifest guarantees that Groq and DistilBERT use identical
test IDs.

## Evaluation contract

Success requires accuracy and macro-F1 of at least 0.70, every class F1 of at
least 0.60, and meaningful improvement over majority-class accuracy.
`scripts/evaluate.py` writes:

- `evaluation_results.json` with per-class metrics and confusion matrix;
- `distilbert_predictions.csv`;
- `confusion_matrix.png`;
- calibration bins, expected calibration error, and
  `reliability_diagram.png`; and
- `error_analysis.csv`, grouped by label pair, confidence, text length,
  sarcasm marker, and concrete-evidence marker.

After results exist, this README must be updated with the dataset's final class
distribution, both models' metrics, a markdown confusion matrix, sample
classifications, three manually verified errors, learned-shortcut analysis,
training decisions, and completed spec/AI-usage reflection. Those sections are
not fabricated before training.

## Inter-annotator workflow

`data/review/second_rater_blinded.csv` contains 30 seeded rows without proposed
or final labels. A genuinely independent person can fill
`second_rater_label`; then run `scripts/score_second_rater.py`. Do not report
Cohen's kappa unless that independent annotation occurred.

## Demo outline (3–5 minutes)

1. State the discourse-classification problem and label boundaries.
2. Show the reviewed data, privacy choices, and locked split.
3. Compare Groq and DistilBERT metrics and confusion matrices.
4. Explain three errors and the calibration diagram.
5. Run 3–5 Gradio examples, including one correct and one known error.
6. Close with limitations: small community-specific dataset, subjective labels,
   and no reliability bonus unless a second person completed the blinded sheet.
