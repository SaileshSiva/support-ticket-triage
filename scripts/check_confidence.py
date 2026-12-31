"""Compare confidence limits, using cross-validation on the training tickets only."""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.prepare import split
from src.train import build_model

train, _ = split(pd.read_csv("data/tickets.csv"))
probabilities = cross_val_predict(
    build_model(), train["text"], train["category"],
    groups=train["wording_id"], cv=GroupKFold(5), method="predict_proba",
)
categories = sorted(train["category"].unique())
correct = [categories[i] for i in probabilities.argmax(axis=1)] == train["category"].to_numpy()
confidence = probabilities.max(axis=1)

print("Limit  Sent to a person  Mistakes caught")
for limit in (0.30, 0.35, 0.40, 0.45, 0.50):
    unsure = confidence < limit
    print(f"{limit:.2f}   {unsure.mean():16.0%}  {unsure[~correct].mean():15.0%}")
