# TakeMeter Project Specification

Status: Milestones 1–2 complete; Milestone 3 prepared for human review.

## Community and task

TakeMeter classifies standalone, opinion-bearing public comments from
`r/reddeadredemption`. The task is discourse classification, not sentiment
analysis. The three labels are mutually exclusive:

- `analysis`: The writer makes a claim and supports it with specific game
  evidence (an event, mission, chapter, mechanic, dialogue, character action,
  or other concrete detail) plus an inferential link.
- `hot_take`: The writer makes a confident evaluative claim, but gives little
  or no concrete support. Confidence may be implicit; profanity is neither
  required nor sufficient.
- `reaction`: The comment is mainly an emotion, preference, memory, or personal
  response and does not develop an argument.

Use the comment's dominant discourse function. Length, sentiment, and character
names are clues only; they never determine a label.

## Canonical examples

These are authored examples, not collected Reddit data.

### `analysis`

1. "Dutch says loyalty matters, but he abandons Arthur during the refinery
   escape. That action makes his later speeches feel like control rather than
   principle."
2. "The slow camp chores support the story because they make the gang feel like
   a community before the later chapters dismantle it."

### `hot_take`

1. "Micah is the most one-dimensional villain Rockstar has ever written."
2. "The epilogue is boring and should have been half as long."

### `reaction`

1. "I cried when Arthur thanked his horse."
2. "I still love riding around Big Valley after a long day."

## Exclusions

Exclude pure questions, polls with no opinion, image/GIF-only material,
deleted or removed text, bot/moderation text, duplicates, comments under five
words, comments that depend on unavailable parent context, and comments whose
main content is a quote or link. Do not retain usernames.

## Decision order and edge cases

1. Is there an opinion-bearing claim or personal response? If no, exclude.
2. Is a claim supported by concrete game evidence and an explained connection?
   If yes, label `analysis`.
3. Is the dominant content a personal feeling, attachment, or experience?
   If yes, label `reaction`.
4. Otherwise, if it is a confident evaluation, label `hot_take`.

Specific evidence without reasoning is not automatically `analysis`.
"Arthur dies on the mountain. Sad." is a reaction. Personal wording does not
automatically mean `reaction`: "I think Dutch manipulates Arthur because..."
is analysis when the evidence and reasoning are developed. Sarcastic evaluation
without support is `hot_take`. A strong emotional conclusion can still be
`analysis` when the argument is dominant.

## Taxonomy stress test

Boundary cases were generated before collection:

| Case | Decision | Resulting clarification |
|---|---|---|
| "I hate Dutch because he leaves Arthur at the refinery." | `analysis` if the abandonment is used to justify the judgment | First-person emotion does not override evidence and reasoning. |
| "Arthur's last ride is the best scene." | `hot_take` | Naming a scene is not enough; the claim lacks support. |
| "Arthur's last ride destroyed me because the music reminded me of my dad." | `reaction` | A reason for a personal feeling is not necessarily game analysis. |
| "The Guarma chapter is rushed: it introduces and resolves a rebellion in a handful of missions." | `analysis` | Concise arguments qualify when evidence and inference are explicit. |
| "Sure, Dutch is a *great* leader." | `hot_take` | Sarcasm remains an unsupported evaluation unless evidence follows. |
| "The camp gets quieter after Rhodes." | Exclude or `analysis` only with a claim | Observation alone is insufficient unless it supports an interpretation. |

Definition changes from the stress test: the specification now distinguishes
"a reason for an emotion" from reasoning about the game; requires an
inferential link rather than mere entity/scene mention; and explicitly treats
sarcasm by its underlying discourse function.

## Collection and annotation plan

Collect public comments from many thread IDs through a public archive endpoint.
Retain comment ID, text, permalink, UTC collection/source timestamps, and
thread ID; discard author fields immediately. Apply exclusions and exact/near
duplicate checks. A transparent heuristic proposes labels only to create a
balanced review queue. Every row has `needs_review=true`; a person must fill
`final_label` before splitting or training.

Target 240 reviewed examples, approximately 80 per class. No class may exceed
70%. Record difficult cases in annotation notes. Generate a blinded, seeded
30-item second-rater sheet. Cohen's kappa is reported only if an independent
person completes it.

## Locked evaluation plan

After review, create one deterministic stratified 70/15/15 split and save its
ID manifest. All models use the same test IDs. Primary metrics are accuracy,
macro-F1, and per-class precision/recall/F1, with confusion matrices.

Success thresholds:

- accuracy >= 0.70;
- macro-F1 >= 0.70;
- every class F1 >= 0.60; and
- a meaningful improvement over majority-class accuracy.

The Groq baseline is zero-shot with definitions and no labeled demonstrations.
It must return one exact label; malformed responses are retried once and all
raw responses are retained. The local model is
`distilbert-base-uncased`, initially trained for 3 epochs at learning rate
`2e-5`, maximum length 256, batch size 8, gradient accumulation 2, weight decay
0.01, and seed 201. Validation macro-F1 selects the checkpoint. Test data is
evaluated once after selection.

## AI Tool Plan

Automation may propose labels, flag duplicates and ambiguous cases, summarize
metrics, and suggest error patterns. It may not silently set final human labels.
The reviewer checks all 240 rows, documents difficult decisions, and verifies
any AI-suggested error pattern against actual examples. Reports must distinguish
completed human work from prepared workflows.

## Stretch-feature amendments

These are specified before implementation:

- Calibration: save confidence bins, bin accuracy, expected calibration error,
  and a reliability diagram.
- Error analysis: quantify errors by label pair, token length, confidence,
  sarcasm markers, evidence markers, and character-name presence; manually
  inspect suggested patterns before making claims.
- Interface: a local Gradio app accepts one comment and returns the predicted
  label, top confidence, and all class probabilities.
- Reliability: provide a blinded 30-item sheet and kappa calculator, but make no
  reliability claim without genuine independent labels.

