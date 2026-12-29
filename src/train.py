"""Train the ticket category classifier."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def build_model():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
        LogisticRegression(max_iter=1000),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="build/data/train.csv")
    parser.add_argument("--model-dir", default="build/model")
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    model = build_model().fit(train["text"], train["category"])
    output = Path(args.model_dir)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "model.joblib")
    print(f"Trained on {len(train)} tickets")
