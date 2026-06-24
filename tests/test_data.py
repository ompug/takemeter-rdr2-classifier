import pandas as pd

from takemeter.data import exclusion_reason, fingerprint, validate_review_frame


def test_fingerprint_ignores_case_and_punctuation():
    assert fingerprint("Arthur is great!") == fingerprint("ARTHUR is great")


def test_pure_question_excluded():
    assert exclusion_reason("How do I get this horse in the game?") == "pure_question"


def test_review_validation_detects_duplicate_ids():
    frame = pd.DataFrame(
        {
            "id": ["x", "x"],
            "text": ["Arthur is the best character.", "Dutch is the worst leader."],
            "proposed_label": ["hot_take", "hot_take"],
            "final_label": ["", ""],
            "notes": ["", ""],
            "source_url": ["https://example.com/1", "https://example.com/2"],
            "needs_review": [True, True],
        }
    )
    assert "duplicate IDs found" in validate_review_frame(frame)

