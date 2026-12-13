from pathlib import Path

import numpy as np
import pandas as pd


def load_market_data(split_dir, splits=("train", "validation")):
    """Load the requested splits and sort each ETF by trading date."""
    split_dir = Path(split_dir)
    market = pd.concat(
        [
            pd.read_csv(split_dir / f"{split}.csv", parse_dates=["date"])
            .assign(split=split)
            for split in splits
        ],
        ignore_index=True,
    )

    if market[["ticker", "date"]].isna().any().any():
        raise ValueError("Every row needs a ticker and trading date.")
    if market.duplicated(["ticker", "date"]).any():
        raise ValueError("Each ticker and trading date must appear only once.")

    return market.sort_values(["ticker", "date"]).reset_index(drop=True)


def build_sequences(data, features, target, *, window=20, horizon=5):
    """Return aligned feature windows, targets, and signal dates.

    The target column must already contain the outcome for each signal date.
    Missing features or targets make that example ineligible.
    """
    if window < 1 or horizon < 1:
        raise ValueError("Window and horizon must be positive.")

    sequences = []
    outcomes = []
    records = []

    ordered = data.sort_values(["ticker", "date"])
    for ticker, rows in ordered.groupby("ticker", sort=False):
        values = rows[features].to_numpy(dtype="float32", na_value=np.nan)
        labels = rows[target].to_numpy(dtype="float32", na_value=np.nan)
        dates = rows["date"].to_numpy()
        splits = rows["split"].to_numpy()

        for end in range(window - 1, len(rows) - horizon):
            label_end = end + horizon
            if splits[end] != splits[label_end] or not np.isfinite(labels[end]):
                continue

            history = values[end - window + 1 : end + 1]
            if not np.isfinite(history).all():
                continue

            sequences.append(history)
            outcomes.append(labels[end])
            records.append({
                "ticker": ticker,
                "date": dates[end],
                "action_date": dates[end + 1],
                "label_end_date": dates[label_end],
                "split": splits[end],
            })

    if not sequences:
        raise ValueError("No eligible sequences. Check the features, target, and dates.")

    return (
        np.stack(sequences),
        np.asarray(outcomes, dtype="float32"),
        pd.DataFrame(records),
    )