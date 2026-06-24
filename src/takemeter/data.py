from __future__ import annotations

import hashlib
import html
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from takemeter import LABELS
from takemeter.taxonomy import normalize_text

REQUIRED_REVIEW_COLUMNS = (
    "id", "text", "proposed_label", "final_label", "notes", "source_url", "needs_review"
)


def fingerprint(text: str) -> str:
    canonical = re.sub(r"[^a-z0-9 ]", "", normalize_text(text).lower())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def clean_public_comment(body: str) -> str:
    text = html.unescape(normalize_text(body))
    text = re.sub(r"https?://\S+", "[link]", text)
    return text


def exclusion_reason(text: str) -> str | None:
    lowered = text.lower().strip()
    words = text.split()
    if lowered in {"[deleted]", "[removed]"}:
        return "deleted"
    if len(words) < 8:
        return "too_short"
    if re.match(
        r"^(how|what|where|when|why|who|does|do|did|can|could|is|are|has|have)\b",
        lowered,
    ) and text.count("?"):
        return "pure_question"
    if any(
        phrase in lowered
        for phrase in (
            "can someone explain", "does anyone know", "how do i", "please help",
            "game crashes", "won't launch", "cant move", "can't move",
        )
    ):
        return "troubleshooting"
    if lowered.startswith(("http://", "https://", "[link]")) and len(words) < 10:
        return "link_only"
    if text.startswith(('"', "“")) and text.endswith(('"', "”")):
        return "quote_only"
    if re.search(r"\b(you need to|you must|just go to|press the|hold the button)\b", lowered):
        return "instructions"
    if "i am a bot" in lowered or "this action was performed automatically" in lowered:
        return "bot"
    if not re.search(
        r"\b(i|my|think|feel|love|hate|best|worst|good|bad|better|worse|"
        r"because|should|would|arthur|dutch|micah|john|game|story|character|"
        r"mission|chapter|ending|scene|writing|rockstar)\b",
        lowered,
    ):
        return "not_opinion_candidate"
    return None


def near_duplicate_pairs(texts: list[str], threshold: float = 0.92) -> list[tuple[int, int, float]]:
    normalized = [normalize_text(text).lower() for text in texts]
    pairs: list[tuple[int, int, float]] = []
    buckets: dict[str, list[int]] = {}
    for idx, text in enumerate(normalized):
        key = " ".join(text.split()[:4])
        buckets.setdefault(key, []).append(idx)
    for indices in buckets.values():
        for pos, left in enumerate(indices):
            for right in indices[pos + 1 :]:
                ratio = SequenceMatcher(None, normalized[left], normalized[right]).ratio()
                if ratio >= threshold:
                    pairs.append((left, right, ratio))
    return pairs


def validate_review_frame(frame: pd.DataFrame, require_final: bool = False) -> list[str]:
    errors: list[str] = []
    missing_columns = [c for c in REQUIRED_REVIEW_COLUMNS if c not in frame.columns]
    if missing_columns:
        return [f"missing columns: {', '.join(missing_columns)}"]
    if frame["id"].isna().any() or frame["text"].isna().any():
        errors.append("id/text contains missing values")
    if frame["id"].duplicated().any():
        errors.append("duplicate IDs found")
    if frame["text"].map(fingerprint).duplicated().any():
        errors.append("exact duplicate texts found")
    bad_proposed = sorted(set(frame["proposed_label"].dropna()) - set(LABELS))
    if bad_proposed:
        errors.append(f"invalid proposed labels: {bad_proposed}")
    if require_final:
        blank = frame["final_label"].fillna("").astype(str).str.strip().eq("")
        if blank.any():
            errors.append(f"{int(blank.sum())} rows lack final_label")
        bad_final = sorted(set(frame.loc[~blank, "final_label"]) - set(LABELS))
        if bad_final:
            errors.append(f"invalid final labels: {bad_final}")
        if not blank.any():
            counts = Counter(frame["final_label"])
            if len(counts) != 3:
                errors.append("final labels do not contain all three classes")
            if max(counts.values(), default=0) / len(frame) > 0.70:
                errors.append("a final-label class exceeds 70%")
        review_flags = frame["needs_review"].astype(str).str.strip().str.lower()
        if review_flags.isin({"true", "1", "yes"}).any():
            errors.append("needs_review is still true for one or more rows")
        difficult_count = frame["notes"].astype(str).str.lower().str.contains("difficult:").sum()
        if difficult_count < 3:
            errors.append("fewer than three notes are marked with 'difficult:'")
    pairs = near_duplicate_pairs(frame["text"].astype(str).tolist())
    if pairs:
        errors.append(f"{len(pairs)} near-duplicate pair(s) found")
    return errors


def load_review_csv(path: str | Path, require_final: bool = False) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False)
    errors = validate_review_frame(frame, require_final=require_final)
    if errors:
        raise ValueError("; ".join(errors))
    return frame
