"""TF-IDF + Logistic Regression. Settings are chosen on the validation set only.

    python train_baseline.py --task sentiment
    python train_baseline.py --task topic
"""
import argparse
import itertools

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

import config
from utils import data_fingerprint, labels_for, load_split, write_csv_safely

GRID = {
    "ngram_range": [(1, 1), (1, 2)],
    "min_df": [1, 2, 5],
    "C": [0.3, 1.0, 3.0, 10.0],
    "class_weight": [None, "balanced"],
}


def build(ngram_range, min_df, C, class_weight) -> Pipeline:
    # Stop words are kept on purpose: removing "not" would change the meaning.
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, sublinear_tf=True,
                                  strip_accents="unicode", max_features=100_000)),
        ("model", LogisticRegression(C=C, class_weight=class_weight, max_iter=3000,
                                     random_state=config.SEED)),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=["sentiment", "topic"])
    args = parser.parse_args()

    train = load_split(args.task, "train")
    val = load_split(args.task, "val")
    classes = labels_for(args.task, pd.concat([train, val]))

    best_score, best_model, rows = -1.0, None, []
    combos = list(itertools.product(*GRID.values()))
    print(f"Trying {len(combos)} settings on {len(train):,} training reviews")
    for number, values in enumerate(combos, start=1):
        params = dict(zip(GRID.keys(), values))
        model = build(**params).fit(train["text"], train["label"])
        score = f1_score(val["label"], model.predict(val["text"]),
                         labels=classes, average="macro", zero_division=0)
        rows.append({**params, "val_macro_f1": score})
        if score > best_score:
            best_score, best_model = score, model
            print(f"  [{number}/{len(combos)}] new best {score:.4f} {params}", flush=True)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.MODELS_DIR / f"baseline_{args.task}.joblib"
    joblib.dump({"model": best_model, "val_macro_f1": best_score,
                 "data_fingerprint": data_fingerprint(train, val)}, path)
    results = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    write_csv_safely(results, config.OUTPUTS_DIR / f"baseline_search_{args.task}.csv")
    print(f"Saved {path} (validation macro F1 {best_score:.4f})")


if __name__ == "__main__":
    main()
