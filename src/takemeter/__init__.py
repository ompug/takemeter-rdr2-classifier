"""TakeMeter package."""

LABELS = ("analysis", "hot_take", "reaction")
LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}

