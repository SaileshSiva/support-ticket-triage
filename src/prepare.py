"""Split the tickets into training and test sets."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def split(tickets, seed=42):
    # Tickets built from the same main sentence stay on one side of the split.
    # Otherwise the test set would only check whether the model remembers sentences.
    folds = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    train_idx, test_idx = next(folds.split(tickets, tickets["category"], tickets["wording_id"]))
    return tickets.iloc[train_idx], tickets.iloc[test_idx]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/tickets.csv")
    parser.add_argument("--output-dir", default="build/data")
    args = parser.parse_args()

    train, test = split(pd.read_csv(args.input))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train.to_csv(output / "train.csv", index=False)
    test.to_csv(output / "test.csv", index=False)
    print(f"Training tickets: {len(train)}, test tickets: {len(test)}")
