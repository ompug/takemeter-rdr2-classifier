from __future__ import annotations

import re

from takemeter import LABELS

EVIDENCE_TERMS = {
    "because", "since", "shows", "means", "therefore", "chapter", "mission",
    "scene", "dialogue", "ending", "epilogue", "camp", "guarma", "refinery",
    "horseshoe", "rhodes", "saint denis", "blackwater", "van horn",
}
REACTION_TERMS = {
    "i love", "i loved", "i hate", "i hated", "i cried", "made me cry",
    "i feel", "i felt", "my favorite", "my favourite", "reminds me",
    "i miss", "heartbreaking", "broke my heart", "goosebumps", "i like",
    "i liked", "i enjoy", "i enjoyed", "made me feel", "made me sad",
    "made me happy", "i was sad", "i was happy", "i was shocked",
    "i laughed", "nostalgia", "emotional", "devastated",
}
EVALUATION_TERMS = {
    "best", "worst", "overrated", "underrated", "boring", "masterpiece",
    "trash", "garbage", "greatest", "awful", "terrible", "amazing",
    "bad writing", "good writing", "perfect", "sucks", "stupid",
    "waste", "rushed", "lazy", "annoying", "unnecessary", "superior",
    "better than", "worse than", "well written", "poorly written",
    "favorite character", "favourite character", "great character",
}
SARCASM_TERMS = {"/s", "yeah right", "sure,", "totally", "as if"}
CHARACTER_TERMS = {
    "arthur", "dutch", "micah", "john", "abigail", "sadie", "hosea",
    "charles", "lenny", "sean", "javier", "bill", "mary", "strauss",
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def marker_flags(text: str) -> dict[str, bool]:
    lowered = normalize_text(text).lower()
    return {
        "has_evidence_marker": any(term in lowered for term in EVIDENCE_TERMS),
        "has_reaction_marker": any(term in lowered for term in REACTION_TERMS),
        "has_evaluation_marker": any(term in lowered for term in EVALUATION_TERMS),
        "has_sarcasm_marker": any(term in lowered for term in SARCASM_TERMS),
        "has_character_name": any(
            re.search(rf"\b{re.escape(term)}\b", lowered) for term in CHARACTER_TERMS
        ),
    }


def propose_label(text: str) -> tuple[str, str]:
    """Transparent weak labeling. Its output always requires human review."""
    words = normalize_text(text).split()
    flags = marker_flags(text)
    lowered = text.lower()
    reasoning_link = any(
        token in lowered for token in ("because", "which", "that makes", "so ", "therefore", "since ")
    )
    if len(words) >= 22 and flags["has_evidence_marker"] and reasoning_link:
        return "analysis", "heuristic: concrete-evidence marker plus reasoning link"
    if flags["has_reaction_marker"] and not (
        len(words) >= 30 and flags["has_evidence_marker"] and reasoning_link
    ):
        return "reaction", "heuristic: personal/emotional response dominates"
    if flags["has_evaluation_marker"]:
        return "hot_take", "heuristic: unsupported evaluative language"
    if len(words) >= 38 and flags["has_evidence_marker"]:
        return "analysis", "heuristic: extended claim with game-specific evidence"
    if re.search(r"\b(i|me|my)\b", lowered) and len(words) <= 35:
        return "reaction", "heuristic: short first-person response"
    return "hot_take", "heuristic: opinion candidate without developed support"


def high_confidence_proposal(text: str) -> tuple[str, str] | None:
    """Return only strong review-queue candidates; this is not a final annotation."""
    words = normalize_text(text).split()
    flags = marker_flags(text)
    lowered = text.lower()
    reasoning_link = any(
        token in lowered
        for token in (
            "because", "which is why", "which shows", "that makes", "therefore",
            "since ", "this shows",
        )
    )
    game_specific = flags["has_character_name"] or flags["has_evidence_marker"]
    if (
        len(words) >= 18
        and game_specific
        and reasoning_link
        and (
            flags["has_evaluation_marker"]
            or re.search(r"\bthink|believe|shows|means|represents|suggests|explains\b", lowered)
        )
    ):
        return "analysis", "heuristic: game-specific evidence connected to an interpretive claim"
    if flags["has_reaction_marker"] and len(words) >= 8:
        return "reaction", "heuristic: explicit personal/emotional response"
    if flags["has_evaluation_marker"] and len(words) >= 8 and not reasoning_link:
        return "hot_take", "heuristic: explicit evaluation without developed support"
    return None


def valid_label(value: str) -> bool:
    return value in LABELS
