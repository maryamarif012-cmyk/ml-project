
import pandas as pd

df = pd.read_csv("data/diabetic_data.csv", low_memory=False)

checks = [
    ("change", "Ch"),
    ("diabetesMed", "Yes")
]

for column, status in checks:

    matching = df[
        df[column].astype(str).str.strip() == status
    ]

    total = len(matching)
    early = (matching["readmitted"] == "<30").sum()

    rate = (early / total * 100) if total else 0

    print("\nColumn:", column)
    print("Status:", status)
    print("Encounters:", total)
    print("Early readmissions:", early)
    print("Early readmission rate:", round(rate, 2), "%")
