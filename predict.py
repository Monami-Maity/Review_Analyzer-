"""Predict sentiment and, for negative reviews, the main complaint.

    python predict.py --text "Stopped working after two days"
    python predict.py --csv reviews.csv --text-column text --output results.csv

Which model is used for each task is read from models/chosen.json
(written by you after evaluation). The default is the TF-IDF baseline.
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd

import config
from utils import combine_title_and_text, protect_for_spreadsheet

TASKS = ("sentiment", "topic")


class BaselineModel:
    name = "TF-IDF + Logistic Regression"

    def __init__(self, task: str):
        path = config.MODELS_DIR / f"baseline_{task}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python train_baseline.py --task {task}")
        # Only load model files you created yourself: joblib files can run code.
        self.model = joblib.load(path)["model"]
        self.labels = list(self.model.classes_)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.model.predict_proba(texts)


class DistilBertModel:
    name = "DistilBERT"

    def __init__(self, task: str):
        # Imported here so the app works without PyTorch when only the baseline is used.
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        folder = config.MODELS_DIR / f"distilbert_{task}"
        if not (folder / "meta.json").exists():
            raise FileNotFoundError(f"{folder} not found. Train it in Colab and copy the folder here.")
        meta = json.loads((folder / "meta.json").read_text())
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder).to(self.device).eval()
        self.labels = meta["labels"]
        self.max_length = meta["max_length"]

    def predict_proba(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        batches = []
        with self.torch.no_grad():
            for start in range(0, len(texts), batch_size):
                encoded = self.tokenizer(texts[start:start + batch_size], truncation=True, padding=True,
                                         max_length=self.max_length, return_tensors="pt").to(self.device)
                batches.append(self.model(**encoded).logits.softmax(dim=1).cpu().numpy())
        return np.vstack(batches)


MODEL_TYPES = {"baseline": BaselineModel, "distilbert": DistilBertModel}


def load_model(kind: str, task: str):
    return MODEL_TYPES[kind](task)


def chosen_models() -> dict[str, str]:
    chosen = {task: "baseline" for task in TASKS}
    path = config.MODELS_DIR / "chosen.json"
    if path.exists():
        chosen.update(json.loads(path.read_text()))
    return chosen


class Analyser:
    def __init__(self, sentiment_model=None, topic_model=None):
        chosen = chosen_models()
        self.sentiment = sentiment_model or load_model(chosen["sentiment"], "sentiment")
        self.topic = topic_model or load_model(chosen["topic"], "topic")

    def analyse(self, texts, titles=None) -> pd.DataFrame:
        texts = list(texts)
        titles = list(titles) if titles is not None else [""] * len(texts)
        # The same cleaning as in training.
        inputs = [combine_title_and_text(title, text) for title, text in zip(titles, texts)]
        result = pd.DataFrame({
            "sentiment": [""] * len(inputs), "sentiment_score": np.nan,
            "complaint_topic": [""] * len(inputs), "topic_score": np.nan,
        })

        usable = [i for i, text in enumerate(inputs) if text]
        if not usable:
            return result
        probabilities = self.sentiment.predict_proba([inputs[i] for i in usable])
        for i, row in zip(usable, probabilities):
            result.loc[i, "sentiment"] = self.sentiment.labels[int(row.argmax())]
            result.loc[i, "sentiment_score"] = round(float(row.max()), 3)

        negative = [i for i in usable if result.loc[i, "sentiment"] == "negative"]
        if negative:
            probabilities = self.topic.predict_proba([inputs[i] for i in negative])
            for i, row in zip(negative, probabilities):
                result.loc[i, "complaint_topic"] = self.topic.labels[int(row.argmax())]
                result.loc[i, "topic_score"] = round(float(row.max()), 3)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--csv")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    analyser = Analyser()
    if args.text is not None:
        print(analyser.analyse([args.text]).iloc[0].to_string())
        return

    frame = pd.read_csv(args.csv, keep_default_na=False)
    if args.text_column not in frame.columns:
        raise SystemExit(f"Column '{args.text_column}' not found. Columns: {list(frame.columns)}")
    predictions = analyser.analyse(frame[args.text_column])
    combined = pd.concat([frame.reset_index(drop=True).drop(columns=predictions.columns, errors="ignore"),
                          predictions], axis=1)
    protect_for_spreadsheet(combined).to_csv(args.output, index=False)
    print(f"Saved {len(combined)} rows to {args.output}")


if __name__ == "__main__":
    main()
