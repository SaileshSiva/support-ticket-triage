"""Train the ticket category classifier."""
import argparse
import os
import shutil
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
    parser.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "build/data"))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "build/model"))
    parser.add_argument(
        "--labels",
        choices=["correct", "shuffled"],
        default="correct",
        help="shuffled trains a deliberately bad model to test the quality gate",
    )
    args = parser.parse_args()

    train = pd.read_csv(Path(args.train_dir) / "train.csv")
    if args.labels == "shuffled":
        train["category"] = train["category"].sample(frac=1, random_state=42).to_numpy()
    model = build_model().fit(train["text"], train["category"])
    output = Path(args.model_dir)
    # Keep the serving code with the model, so each registered version is complete by itself.
    (output / "code").mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).with_name("inference.py"), output / "code")
    joblib.dump(model, output / "model.joblib")
    print(f"Trained on {len(train)} tickets")
