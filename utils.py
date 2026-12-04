"""Helper functions used by several scripts."""
from __future__ import annotations

import hashlib
import html
import os
import re
import tempfile
from pathlib import Path

import pandas as pd

import config

_VIDEO_TAG = re.compile(r"\[\[(?:VIDEOID|ASIN):[^\]]*\]\]", re.IGNORECASE)
_HTML_TAG = re.compile(r"</?(?:br|p|b|i|em|strong|a|span|div)\b[^>]*>", re.IGNORECASE)
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_SPACES = re.compile(r"\s+")
_NOT_ALNUM = re.compile(r"[^a-z0-9]+")
# Titles such as "One Star" or "Five Stars" give away the star rating.
_AUTO_TITLE = re.compile(r"^\s*(?:one|two|three|four|five|[1-5])[\s-]*stars?\s*[.!]*\s*$", re.IGNORECASE)


def clean_text(value) -> str:
    """Remove markup and extra spaces. Case and punctuation are kept."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = html.unescape(str(value))
    text = _VIDEO_TAG.sub(" ", text)
    text = _HTML_TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def combine_title_and_text(title, text) -> str:
    """Build the model input. The same function is used in training and in the app."""
    title, body = clean_text(title), clean_text(text)
    if _AUTO_TITLE.match(title):
        title = ""
    if not title:
        return body
    if not body:
        return title
    separator = " " if title[-1] in ".!?" else ". "
    return title + separator + body


def dedup_key(text) -> str:
    """Texts that differ only in case, spacing or punctuation get the same key."""
    cleaned = clean_text(text).lower()
    key = _NOT_ALNUM.sub(" ", cleaned).strip()
    return key or cleaned


def make_id(key: str) -> str:
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def rating_to_sentiment(rating: float) -> str:
    if rating <= 2:
        return "negative"
    if rating < 4:
        return "neutral"
    return "positive"


def write_csv_safely(frame: pd.DataFrame, path: Path) -> None:
    """Write to a temporary file first, so a crash cannot leave half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(handle)
    try:
        frame.to_csv(temp_name, index=False, encoding="utf-8")
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)


def read_labels(path: Path | None = None) -> pd.DataFrame:
    path = Path(path or config.LABELS_PATH)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python prepare_data.py sentiment")
    # utf-8-sig also handles files re-saved by Excel.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    frame["topic"] = frame["topic"].str.strip().str.lower()
    return frame


def task_dir(task: str) -> Path:
    return config.PROCESSED_DIR / task


def load_split(task: str, split: str) -> pd.DataFrame:
    path = task_dir(task) / f"{split}.csv"
    if not path.exists():
        command = "sentiment" if task == "sentiment" else "topics"
        raise SystemExit(f"{path} not found. Run: python prepare_data.py {command}")
    return pd.read_csv(path, dtype={"review_id": str, "text": str, "label": str}, keep_default_na=False)


def labels_for(task: str, frame: pd.DataFrame) -> list[str]:
    """Class names in a fixed order, limited to those present in the data."""
    present = set(frame["label"])
    base = config.SENTIMENT_LABELS if task == "sentiment" else config.TOPIC_LABELS
    if task == "topic":
        base = list(dict.fromkeys(config.TOPIC_MERGES.get(x, x) for x in base))
    return [name for name in base if name in present]


def data_fingerprint(*frames: pd.DataFrame) -> str:
    """Changes whenever the training or validation data changes."""
    digest = hashlib.sha1()
    for frame in frames:
        for review_id, label in sorted(zip(frame["review_id"], frame["label"])):
            digest.update(f"{review_id}:{label};".encode())
        digest.update(b"|")
    return digest.hexdigest()[:16]


def protect_for_spreadsheet(frame: pd.DataFrame) -> pd.DataFrame:
    """Stop review text such as '=HYPERLINK(...)' running as a spreadsheet formula."""
    safe = frame.copy()

    def protect(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    for column in safe.columns:
        safe[column] = safe[column].map(protect)
    safe.columns = [protect(c) for c in safe.columns]
    return safe
