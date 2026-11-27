"""Download the public PaySim dataset from its author on Kaggle."""
from pathlib import Path

import kagglehub

DATASET_HANDLE = "ealaxi/paysim1"
REQUIRED_COLUMNS = {"step", "type", "amount", "isFraud"}


def download_paysim():
    import pandas as pd

    root = Path(kagglehub.dataset_download(DATASET_HANDLE))
    for candidate in sorted(root.rglob("*.csv")):
        columns = set(pd.read_csv(candidate, nrows=0).columns)
        if REQUIRED_COLUMNS <= columns:
            print(f"PaySim CSV: {candidate.name}")
            return candidate
    raise FileNotFoundError("No CSV with the expected PaySim columns was downloaded.")


if __name__ == "__main__":
    print(download_paysim())
