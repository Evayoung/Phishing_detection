"""Download the UCI Phishing Websites Dataset.

Replaces the previous synthetic data generator with a real dataset download
from the UCI Machine Learning Repository (Mohammad, Thabtah & McCluskey, 2015).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests


UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00559/phishing%20websites%20dataset.csv"
)

FALLBACK_URL = (
    "https://raw.githubusercontent.com/nickoalas/phishing-dataset/"
    "master/phishing.csv"
)


def download_dataset(
    dataset_path: str | Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Download the UCI Phishing Websites Dataset.

    Args:
        dataset_path: Where to save the CSV. Defaults to data/phishing_dataset.csv.
        force: Re-download even if the file already exists.

    Returns:
        Path to the downloaded CSV file.

    Raises:
        RuntimeError: If the download fails from all sources.
    """
    if dataset_path is None:
        dataset_path = Path(__file__).parent.parent / "data" / "phishing_dataset.csv"
    else:
        dataset_path = Path(dataset_path)

    dataset_path.parent.mkdir(parents=True, exist_ok=True)

    if dataset_path.exists() and not force:
        df = pd.read_csv(dataset_path)
        if len(df) > 5000:  # Real dataset has 11,055 rows; synthetic was 5,000
            print(f"Using existing dataset: {dataset_path} ({len(df)} instances)")
            return dataset_path
        # Existing file is likely the old synthetic data — re-download
        print(f"Replacing synthetic dataset ({len(df)} rows) with real UCI data...")

    urls_to_try = [UCI_DATASET_URL, FALLBACK_URL]
    for url in urls_to_try:
        try:
            print(f"Downloading from {url} ...")
            response = requests.get(url, timeout=60)
            if response.status_code == 200:
                dataset_path.write_bytes(response.content)
                df = pd.read_csv(dataset_path)
                print(f"Dataset downloaded: {len(df)} instances, {len(df.columns)} columns")
                return dataset_path
            print(f"  Status {response.status_code} — trying next source...")
        except Exception as e:
            print(f"  Failed: {e}")

    raise RuntimeError(
        "Could not download the dataset automatically.\n"
        "Please download manually from: https://archive.ics.uci.edu/ml/datasets/phishing+websites\n"
        f"and save it to: {dataset_path}"
    )


if __name__ == "__main__":
    path = download_dataset()
    df = pd.read_csv(path)
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns[:5])} ... {list(df.columns[-3:])}")
    print(f"Label distribution:\n{df.iloc[:, -1].value_counts()}")