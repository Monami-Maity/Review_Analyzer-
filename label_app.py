"""Hand-label negative reviews one at a time.  Run: streamlit run label_app.py

Every click is saved straight away, so you can close the tab and continue later.
Read LABELLING_GUIDE.md before you start.
"""
import re

import streamlit as st

import config
from utils import read_labels, write_csv_safely

CHOICES = config.TOPIC_LABELS + ["skip"]


def save_label(review_id: str, topic: str) -> None:
    labels = read_labels()
    labels.loc[labels["review_id"] == review_id, "topic"] = topic
    write_csv_safely(labels, config.LABELS_PATH)


def choose(review_id: str, topic: str) -> None:
    save_label(review_id, topic)
    st.session_state.setdefault("history", []).append(review_id)


def undo() -> None:
    history = st.session_state.get("history", [])
    if history:
        save_label(history.pop(), "")


st.set_page_config(page_title="Complaint labelling")
st.title("Complaint labelling")

if not config.LABELS_PATH.exists():
    st.error("No label sheet yet. Run: python prepare_data.py sentiment")
    st.stop()

labels = read_labels()
done = labels[labels["topic"] != ""]
usable = done[done["topic"] != "skip"]
remaining = labels[labels["topic"] == ""]

st.progress(len(done) / len(labels) if len(labels) else 0.0)
st.write(f"Labelled {len(done)} of {len(labels)} ({len(usable)} usable, {len(done) - len(usable)} skipped)")

with st.sidebar:
    st.subheader("Counts so far")
    for name in CHOICES:
        st.write(f"{name}: {(done['topic'] == name).sum()}")
    st.divider()
    st.markdown(
        "**One main topic only.**\n\n"
        "- **delivery**: shipping, late or missing, damaged in transit, wrong item sent\n"
        "- **quality**: broken, defective, performs badly, not as described\n"
        "- **price**: cost or value is the main complaint, with no clear defect\n"
        "- **service**: seller or maker support, returns, refunds, warranty\n"
        "- **other**: a real complaint that fits none of these, or too vague\n"
        "- **skip**: not a complaint, or unreadable"
    )

st.button("Undo last", on_click=undo, disabled=not st.session_state.get("history"))

# Targeted candidates sit at the end of the sheet, so let the labeller jump to them.
if (remaining["source"] == "targeted").any():
    queue = st.radio("Which rows to label", ["random", "targeted"], horizontal=True)
    selected = remaining[remaining["source"] == queue]
    if selected.empty:
        st.info(f"No unlabelled {queue} rows left. Pick the other option.")
        st.stop()
    remaining = selected

if remaining.empty:
    st.success("All reviews in the sheet are labelled. Now run: python prepare_data.py topics")
    st.stop()

row = remaining.iloc[0]
with st.container(border=True):
    # Escape Markdown symbols so the review shows exactly as written.
    st.markdown(re.sub(r"([\\`*_{}\[\]<>()#+\-.!|$~:])", r"\\\1", row["text"]))

columns = st.columns(len(CHOICES))
for column, name in zip(columns, CHOICES):
    column.button(name, key=f"{name}-{row['review_id']}", on_click=choose, args=(row["review_id"], name))
