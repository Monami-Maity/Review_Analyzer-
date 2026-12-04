"""Check how consistently you label, using Cohen's kappa.

    python label_agreement.py make      # after labelling, copies 100 reviews without labels
    (wait a few days, then fill the 'topic' column of data/labels/recheck.csv)
    python label_agreement.py score
"""
import argparse

import pandas as pd
from sklearn.metrics import cohen_kappa_score

import config
from utils import read_labels, write_csv_safely

RECHECK_PATH = config.LABELS_PATH.parent / "recheck.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["make", "score"])
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    labels = read_labels()

    if args.action == "make":
        if RECHECK_PATH.exists():
            raise SystemExit(f"{RECHECK_PATH} already exists. Delete it only if you want a new round.")
        done = labels[labels["topic"] != ""]
        if done.empty:
            raise SystemExit("Label some reviews first.")
        sample = done.sample(n=min(args.count, len(done)), random_state=config.SEED)
        write_csv_safely(sample[["review_id", "text"]].assign(topic=""), RECHECK_PATH)
        print(f"Saved {len(sample)} unlabelled reviews to {RECHECK_PATH}")
        return

    second = read_labels(RECHECK_PATH)
    merged = labels[["review_id", "topic"]].merge(
        second[["review_id", "topic"]], on="review_id", suffixes=("_first", "_second"))
    merged = merged[(merged["topic_first"] != "") & (merged["topic_second"] != "")]
    if merged.empty:
        raise SystemExit("Fill the 'topic' column in recheck.csv first.")
    agreement = (merged["topic_first"] == merged["topic_second"]).mean()
    kappa = cohen_kappa_score(merged["topic_first"], merged["topic_second"])
    print(f"Reviews compared: {len(merged)}")
    print(f"Same label both times: {agreement:.1%}")
    print(f"Cohen's kappa: {kappa:.3f}")
    print("\nDisagreements (rows: first label, columns: second label):")
    print(pd.crosstab(merged["topic_first"], merged["topic_second"]).to_string())


if __name__ == "__main__":
    main()
