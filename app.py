"""Streamlit screen.  Run: streamlit run app.py"""
import io

import pandas as pd
import streamlit as st

from predict import Analyser
from utils import protect_for_spreadsheet

MAX_ROWS = 5_000

st.set_page_config(page_title="Product Review Analyser", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def get_analyser() -> Analyser:
    return Analyser()


def read_upload(data: bytes) -> pd.DataFrame:
    try:
        return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="latin-1")


def show_charts(results: pd.DataFrame) -> None:
    left, right = st.columns(2)
    with left:
        st.subheader("Sentiment")
        counts = results.loc[results["sentiment"] != "", "sentiment"].value_counts()
        st.bar_chart(counts.reindex(["negative", "neutral", "positive"], fill_value=0))
    with right:
        st.subheader("Top complaints")
        topics = results.loc[results["complaint_topic"] != "", "complaint_topic"].value_counts()
        if topics.empty:
            st.info("No negative reviews found.")
        else:
            st.bar_chart(topics)
            st.dataframe(pd.DataFrame({
                "reviews": topics,
                "share of negative reviews (%)": (100 * topics / topics.sum()).round(1),
            }))


st.title("Product Review Analyser")
st.caption("Predictions can be wrong. Sentiment was learned from star ratings, which only approximate how a buyer felt.")

try:
    analyser = get_analyser()
except (FileNotFoundError, ImportError) as error:
    st.error(str(error))
    st.stop()

st.sidebar.write(f"Sentiment model: **{analyser.sentiment.name}**")
st.sidebar.write(f"Complaint model: **{analyser.topic.name}**")

single_tab, batch_tab = st.tabs(["One review", "CSV upload"])

with single_tab:
    review = st.text_area("Type or paste a review", height=150)
    if st.button("Analyse", type="primary"):
        if not review.strip():
            st.warning("Type a review first.")
        else:
            row = analyser.analyse([review]).iloc[0]
            if not row["sentiment"]:
                st.warning("There is no readable text in that review.")
            else:
                first, second = st.columns(2)
                first.metric("Sentiment", row["sentiment"])
                first.caption(f"Model score: {row['sentiment_score']:.2f}")
                if row["complaint_topic"]:
                    second.metric("Main complaint", row["complaint_topic"])
                    second.caption(f"Model score: {row['topic_score']:.2f}")
                st.caption("A model score is not a guaranteed probability of being correct.")

with batch_tab:
    upload = st.file_uploader("Upload a CSV with one review per row", type=["csv"])
    if upload is None:
        st.info("You can try it with sample_reviews.csv (made-up reviews).")
    else:
        data = upload.getvalue()
        try:
            frame = read_upload(data)
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
            st.error(f"Could not read this CSV: {error}")
            st.stop()
        if frame.empty:
            st.error("The file has no rows.")
            st.stop()
        if len(frame) > MAX_ROWS:
            st.warning(f"Only the first {MAX_ROWS:,} of {len(frame):,} rows will be analysed.")
            frame = frame.head(MAX_ROWS)

        columns = list(frame.columns)
        guess = next((i for i, c in enumerate(columns) if c.strip().lower() in ("text", "review", "review_text")), 0)
        column = st.selectbox("Column that holds the review text", columns, index=guess)

        # Results are kept only for the same file and column.
        signature = (hash(data), column)
        if st.button("Analyse file", type="primary"):
            with st.spinner("Analysing..."):
                predictions = analyser.analyse(frame[column])
                combined = pd.concat(
                    [frame.reset_index(drop=True).drop(columns=predictions.columns, errors="ignore"), predictions],
                    axis=1)
            st.session_state["batch"] = (signature, combined)

        saved = st.session_state.get("batch")
        if saved and saved[0] == signature:
            results = saved[1]
            st.write(f"Analysed {(results['sentiment'] != '').sum():,} of {len(results):,} rows.")
            show_charts(results)
            st.subheader("Results")
            st.dataframe(results)
            st.download_button(
                "Download results (CSV)",
                protect_for_spreadsheet(results).to_csv(index=False).encode("utf-8-sig"),
                file_name="review_results.csv", mime="text/csv")
