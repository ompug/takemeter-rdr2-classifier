from takemeter import LABELS
from takemeter.taxonomy import high_confidence_proposal, propose_label


def test_proposed_labels_are_valid():
    examples = [
        "Dutch is the worst leader in the entire game.",
        "I cried during Arthur's final ride and still feel sad about it.",
        (
            "Dutch claims loyalty matters, but he leaves Arthur at the refinery, "
            "which shows that his speeches are about control."
        ),
    ]
    assert all(propose_label(text)[0] in LABELS for text in examples)


def test_strong_analysis_candidate():
    text = (
        "Dutch claims loyalty matters, but he leaves Arthur during the refinery mission, "
        "which shows that his speeches are really about controlling the gang."
    )
    assert high_confidence_proposal(text)[0] == "analysis"

