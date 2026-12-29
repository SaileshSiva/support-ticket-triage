"""Pass or reject a model by comparing its scores with the agreed minimums."""
import argparse
import json
import sys
from pathlib import Path


def find_failures(metrics, minimums):
    scores = [("macro F1", metrics.get("macro_f1"), minimums["min_macro_f1"])]
    for category in minimums["categories"]:
        recall = metrics.get("recall", {}).get(category)
        scores.append((f"recall for {category}", recall, minimums["min_category_recall"]))

    failures = []
    for name, score, minimum in scores:
        if score is None:
            failures.append(f"{name} is missing")
        elif not 0 <= score <= 1:
            failures.append(f"{name} is {score}, which is not a valid score")
        elif score < minimum:
            failures.append(f"{name} is {score}, minimum is {minimum}")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="build/evaluation/metrics.json")
    parser.add_argument("--minimums", default="config/gate.json")
    args = parser.parse_args()

    if not Path(args.metrics).exists():
        sys.exit(f"REJECTED: no scores found at {args.metrics}")
    failures = find_failures(
        json.loads(Path(args.metrics).read_text()), json.loads(Path(args.minimums).read_text())
    )
    if failures:
        sys.exit("REJECTED: the model must not be registered\n- " + "\n- ".join(failures))
    print("PASSED: the model can be registered")
