"""Take a random sample of reviews from one Amazon Reviews 2023 category.

The file is read line by line, so the whole category is never held in memory.
Reservoir sampling gives every review the same chance of being picked, so the
sample keeps the category's natural mix of star ratings.

    python download_data.py                     # stream from McAuley Lab
    python download_data.py --input file.jsonl.gz   # use a file you downloaded
    python download_data.py --max-lines 20000   # quick trial only (NOT random)
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import random
import urllib.request

import pandas as pd

import config
from utils import write_csv_safely


def open_lines(source: str):
    if source.startswith(("http://", "https://")):
        request = urllib.request.Request(source, headers={"User-Agent": "student-project"})
        response = urllib.request.urlopen(request, timeout=120)
        return io.TextIOWrapper(gzip.GzipFile(fileobj=response), encoding="utf-8")
    if source.endswith(".gz"):
        return gzip.open(source, "rt", encoding="utf-8")
    return open(source, "r", encoding="utf-8")


def reservoir_sample(lines, size: int, seed: int, max_lines: int | None = None):
    rng = random.Random(seed)
    sample: list[dict] = []
    seen = 0
    bad = 0
    for line_number, line in enumerate(lines, start=1):
        if max_lines and line_number > max_lines:
            break
        try:
            record = json.loads(line)
            rating = float(record["rating"])
        except (ValueError, KeyError, TypeError):
            bad += 1
            continue
        row = {"rating": rating, "title": record.get("title") or "", "text": record.get("text") or ""}
        seen += 1
        if len(sample) < size:
            sample.append(row)
        else:
            position = rng.randrange(seen)
            if position < size:
                sample[position] = row
        if line_number % 200_000 == 0:
            print(f"  read {line_number:,} lines", flush=True)
    return sample, seen, bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default=config.CATEGORY)
    parser.add_argument("--input", help="Local .jsonl or .jsonl.gz file")
    parser.add_argument("--sample-size", type=int, default=60_000)
    parser.add_argument("--max-lines", type=int, help="Stop early (testing only)")
    args = parser.parse_args()

    source = args.input or config.DATA_URL.format(category=args.category)
    print(f"Reading {source}")
    with open_lines(source) as lines:
        sample, seen, bad = reservoir_sample(lines, args.sample_size, config.SEED, args.max_lines)

    if not sample:
        raise SystemExit("No reviews were read. Check the category name or input file.")

    frame = pd.DataFrame(sample)
    write_csv_safely(frame, config.RAW_PATH)
    print(f"Read {seen:,} reviews ({bad:,} bad lines skipped).")
    print(f"Saved {len(frame):,} sampled reviews to {config.RAW_PATH}")
    print(frame["rating"].value_counts().sort_index().to_string())
    if args.max_lines:
        print("WARNING: --max-lines was used, so this is not a random sample of the category.")


if __name__ == "__main__":
    main()
