"""Measure the trained model on the test set."""
import argparse
import json
import math
import tarfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score


def round_down(score):
    # Rounding up could lift a score over the quality gate minimum.
    return math.floor(score * 10000) / 10000


def evaluate(model, test):
    predicted = model.predict(test["text"])
    labels = sorted(test["category"].unique())
    recalls = recall_score(test["category"], predicted, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": round_down(accuracy_score(test["category"], predicted)),
        "macro_f1": round_down(f1_score(test["category"], predicted, average="macro", zero_division=0)),
        "recall": {label: round_down(value) for label, value in zip(labels, recalls)},
        "test_tickets": len(test),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", default="build/data/test.csv")
    parser.add_argument("--model-dir", default="build/model")
    parser.add_argument("--output-dir", default="build/evaluation")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    # SageMaker delivers the trained model as an archive.
    if (model_dir / "model.tar.gz").exists():
        with tarfile.open(model_dir / "model.tar.gz") as archive:
            archive.extractall(model_dir)
    metrics = evaluate(joblib.load(model_dir / "model.joblib"), pd.read_csv(args.test))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
