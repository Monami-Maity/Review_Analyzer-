"""Compare the models on the same reviews.

    python evaluate.py --split val     # use as often as you like while tuning
    python evaluate.py --split test    # final comparison, after all tuning is done

Reports macro F1, per-class precision and recall, confusion matrices, a
bootstrap interval for the DistilBERT gain, and CPU/GPU prediction time.
"""
import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, f1_score

import config
from predict import load_model
from utils import data_fingerprint, labels_for, load_split


def macro_f1(truth, predicted, labels) -> float:
    return f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)


def bootstrap_gain(truth, baseline, advanced, labels, rounds: int = 1000) -> tuple[float, float]:
    """95% interval for (advanced - baseline) macro F1, resampling the same reviews for both."""
    rng = np.random.default_rng(config.SEED)
    index = {name: i for i, name in enumerate(labels)}
    truth, baseline, advanced = (np.array([index[x] for x in values]) for values in (truth, baseline, advanced))
    size, k = len(truth), len(labels)

    def fast_macro_f1(y, p):
        matrix = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
        denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
        return float(np.mean(2 * np.diag(matrix) / np.maximum(denominator, 1)))

    gains = []
    for _ in range(rounds):
        rows = rng.integers(0, size, size)
        gains.append(fast_macro_f1(truth[rows], advanced[rows]) - fast_macro_f1(truth[rows], baseline[rows]))
    low, high = np.percentile(gains, [2.5, 97.5])
    return float(low), float(high)


def decide(gain: float, low: float) -> str:
    return "distilbert" if gain >= config.MIN_MEANINGFUL_GAIN and low > 0 else "baseline"


def milliseconds_per_review(model, texts) -> float:
    """Time one review at a time, as when a user types a single review."""
    sample = list(texts[:50])
    model.predict_proba(sample[:1])  # warm up
    started = time.perf_counter()
    for text in sample:
        model.predict_proba([text])
    return 1000 * (time.perf_counter() - started) / len(sample)


def evaluate_task(task: str, split: str, kinds: list[str]) -> dict | None:
    data = load_split(task, split)
    train, val = load_split(task, "train"), load_split(task, "val")
    labels = labels_for(task, pd.concat([train, val, data]))
    folder = config.OUTPUTS_DIR / split / task
    folder.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 20} {task} / {split} ({len(data):,} reviews) {'=' * 20}")

    majority = train["label"].mode()[0]
    summary = {"reviews": len(data),
               "majority_class_macro_f1": macro_f1(data["label"], [majority] * len(data), labels),
               "models": {}}
    print(f"Always guessing '{majority}': macro F1 {summary['majority_class_macro_f1']:.4f}")

    predictions = {}
    for kind in kinds:
        try:
            model = load_model(kind, task)
        except (FileNotFoundError, ImportError) as error:
            print(f"Skipping {kind}: {error}")
            continue
        check_fingerprint(kind, task, train, val)
        probabilities = model.predict_proba(list(data["text"]))
        predicted = [model.labels[i] for i in probabilities.argmax(axis=1)]
        predictions[kind] = predicted

        report = classification_report(data["label"], predicted, labels=labels, zero_division=0, output_dict=True)
        score = macro_f1(data["label"], predicted, labels)
        speed = milliseconds_per_review(model, list(data["text"]))
        summary["models"][kind] = {
            "macro_f1": score,
            "per_class": {name: report[name] for name in labels},
            "ms_per_review": speed,
            "device": getattr(model, "device", "cpu"),
        }
        print(f"\n{model.name}: macro F1 {score:.4f}, {speed:.1f} ms per review")
        print(classification_report(data["label"], predicted, labels=labels, zero_division=0, digits=3))

        matrix = confusion_matrix(data["label"], predicted, labels=labels)
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(folder / f"confusion_{kind}.csv")
        figure, axis = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=axis, cmap="Blues", colorbar=False)
        axis.set_title(f"{task}: {model.name} ({split})")
        plt.setp(axis.get_xticklabels(), rotation=30, ha="right")
        figure.tight_layout()
        figure.savefig(folder / f"confusion_{kind}.png", dpi=150)
        plt.close(figure)

        errors = data.assign(predicted=predicted)
        errors[errors["label"] != errors["predicted"]].to_csv(folder / f"errors_{kind}.csv", index=False)

    if not predictions:
        return None
    if {"baseline", "distilbert"} <= predictions.keys():
        gain = (summary["models"]["distilbert"]["macro_f1"] - summary["models"]["baseline"]["macro_f1"])
        low, high = bootstrap_gain(data["label"], predictions["baseline"], predictions["distilbert"], labels)
        summary["distilbert_gain"] = gain
        summary["gain_95_interval"] = [low, high]
        summary["rule_says"] = decide(gain, low)
        print(f"DistilBERT gain: {gain:+.4f} (95% interval {low:+.4f} to {high:+.4f})")
        print(f"Decision rule (gain >= {config.MIN_MEANINGFUL_GAIN} and interval above 0): use {summary['rule_says']}")

    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved results to {folder}")
    return summary


def check_fingerprint(kind, task, train, val) -> None:
    """Warn if a model was trained on different data from what is on disk now."""
    expected = data_fingerprint(train, val)
    if kind == "baseline":
        import joblib
        saved = joblib.load(config.MODELS_DIR / f"baseline_{task}.joblib").get("data_fingerprint")
    else:
        meta = config.MODELS_DIR / f"distilbert_{task}" / "meta.json"
        saved = json.loads(meta.read_text()).get("data_fingerprint")
    if saved != expected:
        print(f"WARNING: the {kind} {task} model was trained on different data. Retrain it before comparing.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--task", choices=["sentiment", "topic", "both"], default="both")
    parser.add_argument("--models", nargs="+", choices=["baseline", "distilbert"], default=["baseline", "distilbert"])
    args = parser.parse_args()

    tasks = ["sentiment", "topic"] if args.task == "both" else [args.task]
    for task in tasks:
        evaluate_task(task, args.split, args.models)
    if args.split == "test":
        print("\nThese are test results. Do not tune anything based on them.")
        print('Now write your choice to models/chosen.json, for example: {"sentiment": "baseline", "topic": "baseline"}')


if __name__ == "__main__":
    main()
