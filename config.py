"""Shared settings. Change values here, not inside the other scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "reviews_sample.csv"
PROCESSED_DIR = DATA_DIR / "processed"
LABELS_PATH = DATA_DIR / "labels" / "topic_labels.csv"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

SEED = 42

# One Amazon Reviews 2023 category.
CATEGORY = "Appliances"
DATA_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
    "raw/review_categories/{category}.jsonl.gz"
)

SENTIMENT_LABELS = ["negative", "neutral", "positive"]
TOPIC_LABELS = ["delivery", "quality", "price", "service", "other"]

# Merge rare topics here BEFORE you look at any test result. Example:
# TOPIC_MERGES = {"delivery": "delivery_service", "service": "delivery_service"}
TOPIC_MERGES: dict[str, str] = {}

# Reviews with fewer words than this are dropped from the dataset.
MIN_WORDS = 3

DISTILBERT_NAME = "distilbert-base-uncased"
MAX_LENGTH = {"sentiment": 128, "topic": 256}

# DistilBERT replaces TF-IDF only if BOTH are true on the test set:
#   1. its macro F1 is at least this much higher, and
#   2. the 95% bootstrap interval of the difference is entirely above zero.
MIN_MEANINGFUL_GAIN = 0.02
