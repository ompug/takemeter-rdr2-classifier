import pandas as pd

from takemeter.split import make_stratified_split


def test_split_is_deterministic_and_stratified():
    frame = pd.DataFrame(
        [
            {"id": f"{label}-{index}", "final_label": label}
            for label in ("analysis", "hot_take", "reaction")
            for index in range(40)
        ]
    )
    first = make_stratified_split(frame)
    second = make_stratified_split(frame)
    pd.testing.assert_frame_equal(first, second)
    assert first["split"].value_counts().to_dict() == {
        "train": 84,
        "validation": 18,
        "test": 18,
    }
    assert set(first.groupby("split")["final_label"].nunique()) == {3}

