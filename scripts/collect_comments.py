#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from takemeter import LABELS
from takemeter.data import clean_public_comment, exclusion_reason, fingerprint
from takemeter.taxonomy import high_confidence_proposal

ENDPOINT = "https://api.pullpush.io/reddit/search/comment/"


def fetch_page(before: int | None, size: int, timeout: int = 45) -> list[dict]:
    params: dict[str, str | int] = {
        "subreddit": "reddeadredemption",
        "size": size,
        "sort": "desc",
        "sort_type": "created_utc",
    }
    if before:
        params["before"] = before
    response = requests.get(
        ENDPOINT,
        params=params,
        timeout=timeout,
        headers={"User-Agent": "TakeMeter/1.0 academic coursework"},
    )
    response.raise_for_status()
    return response.json().get("data", [])


def collect_pool(pages: int, page_size: int, pause: float) -> list[dict]:
    rows: list[dict] = []
    before: int | None = None
    for _ in range(pages):
        batch = fetch_page(before, page_size)
        if not batch:
            break
        rows.extend(batch)
        timestamps = [int(item["created_utc"]) for item in batch if item.get("created_utc")]
        if not timestamps:
            break
        next_before = min(timestamps) - 1
        if before == next_before:
            break
        before = next_before
        time.sleep(pause)
    return rows


def prepare_candidates(raw: list[dict]) -> tuple[list[dict], dict[str, int]]:
    accepted: list[dict] = []
    excluded: defaultdict[str, int] = defaultdict(int)
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    for item in raw:
        comment_id = str(item.get("id", "")).strip()
        text = clean_public_comment(str(item.get("body", "")))
        reason = exclusion_reason(text)
        if not comment_id or comment_id in seen_ids:
            excluded["duplicate_id"] += 1
            continue
        digest = fingerprint(text)
        if digest in seen_texts:
            excluded["duplicate_text"] += 1
            continue
        if reason:
            excluded[reason] += 1
            continue
        proposal = high_confidence_proposal(text)
        if proposal is None:
            excluded["weak_opinion_candidate"] += 1
            continue
        label, rationale = proposal
        permalink = item.get("permalink") or (
            f"/r/reddeadredemption/comments/_/_/{comment_id}/"
        )
        thread_id = str(item.get("link_id", "")).removeprefix("t3_")
        accepted.append(
            {
                "id": comment_id,
                "text": text,
                "proposed_label": label,
                "final_label": "",
                "notes": rationale,
                "source_url": f"https://www.reddit.com{permalink}",
                "needs_review": True,
                "thread_id": thread_id,
                "source_created_utc": datetime.fromtimestamp(
                    float(item.get("created_utc", 0)), tz=timezone.utc
                ).isoformat(),
            }
        )
        seen_ids.add(comment_id)
        seen_texts.add(digest)
    return accepted, dict(excluded)


def balanced_sample(candidates: list[dict], per_label: int, seed: int) -> pd.DataFrame:
    frame = pd.DataFrame(candidates)
    selected: list[pd.DataFrame] = []
    for label in LABELS:
        group = frame[frame["proposed_label"] == label].copy()
        if len(group) < per_label:
            raise RuntimeError(
                f"Only {len(group)} usable {label} candidates; need {per_label}. "
                "Increase --pages."
            )
        # Prefer thread diversity, then randomly fill the balance.
        diverse = group.sample(frac=1, random_state=seed).drop_duplicates("thread_id")
        chosen = diverse.head(per_label)
        if len(chosen) < per_label:
            remainder = group[~group["id"].isin(chosen["id"])]
            chosen = pd.concat(
                [chosen, remainder.sample(per_label - len(chosen), random_state=seed)]
            )
        selected.append(chosen)
    output = pd.concat(selected).sample(frac=1, random_state=seed).reset_index(drop=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=15)
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--per-label", type=int, default=80)
    parser.add_argument("--pause", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=201)
    parser.add_argument("--output", default="data/review/comments_for_review.csv")
    parser.add_argument("--metadata", default="data/review/collection_metadata.json")
    args = parser.parse_args()

    raw = collect_pool(args.pages, args.page_size, args.pause)
    candidates, excluded = prepare_candidates(raw)
    review = balanced_sample(candidates, args.per_label, args.seed)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    review.to_csv(output_path, index=False)
    metadata = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": ENDPOINT,
        "community": "r/reddeadredemption",
        "raw_records": len(raw),
        "usable_candidates": len(candidates),
        "selected_records": len(review),
        "selected_proposed_distribution": review["proposed_label"].value_counts().to_dict(),
        "unique_threads": int(review["thread_id"].nunique()),
        "excluded": excluded,
        "privacy": "Author/user fields were not retained.",
        "warning": "All proposed labels require human review; final_label is intentionally blank.",
    }
    metadata_path = Path(args.metadata)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
