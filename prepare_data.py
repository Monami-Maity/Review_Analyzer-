"""Clean the data, remove duplicates, label sentiment and split it.

    python prepare_data.py sentiment
        cleans, splits 70/15/15 and creates the topic labelling sheet
    python prepare_data.py add-targeted --topic delivery --count 100
        adds keyword-matched candidates for a rare topic (training use only)
    python prepare_data.py topics
        splits your hand-labelled reviews for the topic classifier
"""
from __future__ import annotations

import argparse
import json
import re

import pandas as pd
from sklearn.model_selection import train_test_split

import config
from utils import (
    clean_text,
    combine_title_and_text,
    dedup_key,
    make_id,
    rating_to_sentiment,
    read_labels,
    task_dir,
    write_csv_safely,
)

# Used only to FIND candidates. You still decide each label by reading the review.
TOPIC_KEYWORDS = {
    "delivery": r"\b(?:deliver\w*|shipping|shipped|shipment|arriv\w*|package\w*|packaging|courier|never (?:came|received)|late)\b",
    "service": r"\b(?:customer service|seller|support|refund\w*|return\w*|replacement|warranty|contacted|respon[sd]\w*)\b",
    "price": r"\b(?:price\w*|expensive|overpriced|cost\w*|cheaper|money|worth)\b",
    "quality": r"\b(?:broke\w*|defect\w*|stopped working|leak\w*|flimsy|poor quality|does ?n[o']t work)\b",
}


# ---------- sentiment ----------

def clean_reviews(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report = {"raw_rows": len(raw)}
    frame = raw.copy()
    frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce")
    frame = frame[frame["rating"].between(1, 5)]
    report["after_valid_rating"] = len(frame)

    frame["body"] = frame["text"].map(clean_text)
    frame["text"] = [combine_title_and_text(t, b) for t, b in zip(frame["title"], frame["body"])]
    frame = frame[frame["text"].str.split().str.len() >= config.MIN_WORDS].copy()
    report["after_removing_very_short"] = len(frame)

    frame["label"] = frame["rating"].map(rating_to_sentiment)
    # Duplicates are judged on the review body (or the full text if there is no body).
    frame["key"] = [dedup_key(b if len(b.split()) >= config.MIN_WORDS else t)
                    for b, t in zip(frame["body"], frame["text"])]

    # The same text with two different labels is unreliable, so drop every copy.
    label_count = frame.groupby("key")["label"].transform("nunique")
    report["dropped_conflicting_labels"] = int((label_count > 1).sum())
    frame = frame[label_count == 1]

    before = len(frame)
    frame = frame.drop_duplicates(subset="key", keep="first")
    # Also remove identical model inputs that had different bodies.
    frame = frame.loc[~frame["text"].map(dedup_key).duplicated()]
    report["dropped_duplicates"] = before - len(frame)

    frame = frame.assign(review_id=frame["key"].map(make_id))
    report["final_rows"] = len(frame)
    # The star rating is deliberately not saved: neither model may see it.
    return frame[["review_id", "text", "label"]].reset_index(drop=True), report


def split_70_15_15(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    train, rest = train_test_split(frame, test_size=0.30, stratify=frame["label"], random_state=config.SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=config.SEED)
    return {"train": train, "val": val, "test": test}


def save_splits(task: str, splits: dict[str, pd.DataFrame]) -> None:
    for name, part in splits.items():
        write_csv_safely(part[["review_id", "text", "label"]], task_dir(task) / f"{name}.csv")
    table = pd.DataFrame({name: part["label"].value_counts() for name, part in splits.items()})
    print(table.fillna(0).astype(int).to_string())


def make_label_sheet(cleaned: pd.DataFrame, size: int) -> None:
    if config.LABELS_PATH.exists():
        print(f"Kept your existing label sheet: {config.LABELS_PATH}")
        return
    negatives = cleaned[cleaned["label"] == "negative"]
    pool = negatives.sample(n=min(size, len(negatives)), random_state=config.SEED)
    sheet = pool[["review_id", "text"]].assign(source="random", topic="")
    write_csv_safely(sheet, config.LABELS_PATH)
    print(f"Created a labelling sheet with {len(sheet):,} negative reviews: {config.LABELS_PATH}")


def run_sentiment(args) -> None:
    if not config.RAW_PATH.exists():
        raise SystemExit("No raw data. Run: python download_data.py")
    raw = pd.read_csv(config.RAW_PATH, keep_default_na=False)
    cleaned, report = clean_reviews(raw)
    print(json.dumps(report, indent=2))
    write_csv_safely(cleaned, config.PROCESSED_DIR / "all_reviews.csv")
    (config.PROCESSED_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    print("\nSentiment split:")
    save_splits("sentiment", split_70_15_15(cleaned))
    make_label_sheet(cleaned, args.label_pool)


# ---------- extra candidates for rare topics ----------

def run_add_targeted(args) -> None:
    labels = read_labels()
    cleaned = pd.read_csv(config.PROCESSED_DIR / "all_reviews.csv", keep_default_na=False, dtype={"review_id": str})
    pool = cleaned[(cleaned["label"] == "negative") & ~cleaned["review_id"].isin(set(labels["review_id"]))]
    pattern = re.compile(TOPIC_KEYWORDS[args.topic], re.IGNORECASE)
    matches = pool[pool["text"].map(lambda t: bool(pattern.search(t)))]
    chosen = matches.sample(n=min(args.count, len(matches)), random_state=config.SEED)
    extra = chosen[["review_id", "text"]].assign(source="targeted", topic="")
    write_csv_safely(pd.concat([labels, extra], ignore_index=True), config.LABELS_PATH)
    print(f"Added {len(extra)} candidates for '{args.topic}'. They will only be used for training.")


# ---------- topics ----------

def hash_split(review_id: str) -> str:
    """A fixed 70/15/15 assignment. Labelling more reviews never moves old ones."""
    bucket = int(make_id(f"{config.SEED}:{review_id}")[:8], 16) % 100
    if bucket < 70:
        return "train"
    return "val" if bucket < 85 else "test"


def split_topics(labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    labelled = labels[(labels["topic"] != "") & (labels["topic"] != "skip")].copy()
    unknown = sorted(set(labelled["topic"]) - set(config.TOPIC_LABELS))
    if unknown:
        raise SystemExit(f"Unknown topic names in the label sheet: {unknown}. Allowed: {config.TOPIC_LABELS} or skip.")
    if labelled["review_id"].duplicated().any():
        raise SystemExit("The label sheet has repeated review_id values. Remove the extra rows.")
    labelled["label"] = labelled["topic"].replace(config.TOPIC_MERGES)
    labelled["split"] = [
        "train" if source == "targeted" else hash_split(review_id)
        for review_id, source in zip(labelled["review_id"], labelled["source"])
    ]
    return {name: labelled[labelled["split"] == name] for name in ("train", "val", "test")}


def run_topics(_args) -> None:
    splits = split_topics(read_labels())
    total = sum(len(part) for part in splits.values())
    if total == 0:
        raise SystemExit("No labelled reviews yet. Run: streamlit run label_app.py")
    classes = sorted(set().union(*(set(part["label"]) for part in splits.values())))
    missing = [c for c in classes if c not in set(splits["train"]["label"])]
    if len(classes) < 2 or missing or splits["val"].empty or splits["test"].empty:
        raise SystemExit(f"Not enough labels to split yet ({total} usable). Label more reviews.")
    print(f"Usable labelled reviews: {total}\n")
    save_splits("topic", splits)
    for label in classes:
        small = [n for n in ("val", "test") if (splits[n]["label"] == label).sum() < 15]
        if small:
            print(f"WARNING: '{label}' has fewer than 15 reviews in {small}. Its score will be unreliable. "
                  "Label more random reviews, or merge classes in config.TOPIC_MERGES.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    sentiment = commands.add_parser("sentiment")
    sentiment.add_argument("--label-pool", type=int, default=1600, help="Negative reviews to put in the label sheet")
    sentiment.set_defaults(run=run_sentiment)

    targeted = commands.add_parser("add-targeted")
    targeted.add_argument("--topic", required=True, choices=sorted(TOPIC_KEYWORDS))
    targeted.add_argument("--count", type=int, default=100)
    targeted.set_defaults(run=run_add_targeted)

    commands.add_parser("topics").set_defaults(run=run_topics)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
