# Product Review Analyser

Sellers cannot easily read thousands of reviews to learn what customers dislike.
This app predicts each review's sentiment (positive, neutral, negative). For negative
reviews it also predicts the main complaint: delivery, quality, price, service or other.

## Data

- Source: [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab), category: **Appliances**
- Sample: random sample of 60,000 reviews, 55,134 left after cleaning
- Terms: the maintainers say they are [not in a position to assign a license](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/discussions/1)
  to the dataset or set its terms of use, and describe it as primarily for research.
  This is a non-commercial student project. No review data or trained model is included here.
- Citation: Hou et al. (2024), *Bridging Language and Items for Retrieval and Recommendation*, arXiv:2403.03952

**Sentiment labels come from star ratings** (1-2 negative, 3 neutral, 4-5 positive).
Star ratings only approximate sentiment: some reviews have text that disagrees with their rating.

**Complaint labels** were assigned by hand to 1,600 negative reviews using
[LABELLING_GUIDE.md](LABELLING_GUIDE.md). One person did the labelling; a second pass for self-agreement was not performed.

## Method

1. Clean markup, remove automatic titles such as "One Star" (they reveal the rating),
   drop reviews under 3 words, remove duplicates, then split.
2. Sentiment: stratified 70/15/15 split.
3. Complaint topic: fixed hash-based split of about 70/15/15 of the randomly chosen reviews.
   Any keyword-searched extra examples are used for training only.
4. Two separate classifiers per approach: TF-IDF + Logistic Regression, and fine-tuned DistilBERT.
5. Settings were tuned on validation data only. The star rating is never a model input.
6. Rule fixed before testing: use DistilBERT only if its test macro F1 is at least 0.02 higher
   and the 95% paired bootstrap interval of the gain is above zero.

Merged complaint classes: none

## Evaluation results

| Task | Evaluated reviews | Majority-class macro F1 | TF-IDF macro F1 | DistilBERT macro F1 | Gain (95% interval) | Model used |
| --- | --- | --- | --- | --- | --- | --- |
| Sentiment | 8,270 | 0.2927 | 0.6914 | 0.7343 | +0.0429 (+0.0297 to +0.0565) | distilbert |
| Complaint topic | 140 | 0.1186 | 0.2581 | 0.2296 | -0.0285 (-0.1476 to +0.0774) | baseline |

### Per-class recall

| Task | Class | Support | TF-IDF recall | DistilBERT recall |
| --- | --- | --- | --- | --- |
| Sentiment | negative | 1,361 | 0.827 | 0.841 |
| Sentiment | neutral | 438 | 0.409 | 0.489 |
| Sentiment | positive | 6,471 | 0.924 | 0.954 |
| Complaint topic | delivery | 5 | 0.000 | 0.000 |
| Complaint topic | quality | 59 | 0.407 | 0.729 |
| Complaint topic | price | 5 | 0.200 | 0.000 |
| Complaint topic | service | 39 | 0.308 | 0.308 |
| Complaint topic | other | 32 | 0.312 | 0.156 |

### Confusion matrices

| Sentiment (TF-IDF) | Sentiment (DistilBERT) |
| --- | --- |
| ![Sentiment TF-IDF](outputs/val/sentiment/confusion_baseline.png) | ![Sentiment DistilBERT](outputs/val/sentiment/confusion_distilbert.png) |

| Complaint Topic (TF-IDF) | Complaint Topic (DistilBERT) |
| --- | --- |
| ![Complaint Topic TF-IDF](outputs/val/topic/confusion_baseline.png) | ![Complaint Topic DistilBERT](outputs/val/topic/confusion_distilbert.png) |

### Why I chose each model

- **Sentiment (`distilbert`)**: DistilBERT outperformed the TF-IDF + Logistic Regression baseline with a macro F1 gain of +0.0429 (0.7343 vs. 0.6914), and the entire 95% bootstrap confidence interval (+0.0297 to +0.0565) is well above zero. It showed the strongest improvement on the hardest class, `neutral` (recall rose from 0.409 to 0.489), while also improving recall on `negative` and `positive` reviews. Although DistilBERT is slower (29.4 ms vs. 0.4 ms per review) and larger, it met the pre-specified decision rule and provides meaningfully better accuracy.
- **Complaint topic (`baseline`)**: The TF-IDF + Logistic Regression baseline outperformed DistilBERT (0.2581 vs. 0.2296 macro F1), resulting in a negative gain of -0.0285 (95% interval -0.1476 to +0.0774). While DistilBERT achieved higher recall on the majority `quality` class (0.729 vs. 0.407), it collapsed on rare/minority classes like `price` (0.000 vs. 0.200) and `other` (0.156 vs. 0.312). Following the decision rule—and benefiting from much faster inference (0.4 ms vs. 27.9 ms per review) and a much smaller model footprint—the TF-IDF baseline was selected.

### Error analysis

Based on the per-class performance and inspection of misclassified examples in `outputs/val/sentiment/errors_distilbert.csv` and `outputs/val/topic/errors_baseline.csv`:

- **Sentiment (`distilbert`)**:
  - `neutral` (3-star) reviews are the largest source of error (0.489 recall), often because mixed feedback ("works well, but a bit noisy") reads as either positive or negative.
  - Star-rating noise causes false errors when a customer writes a positive or neutral comment but leaves a low star rating (or vice versa).
- **Complaint topic (`baseline`)**:
  - Rare classes (`delivery` and `price`, each with only 5 validation examples) have very low recall (`0.000` and `0.200`) due to limited training examples.
  - Many negative appliance reviews mention multiple issues at once (e.g., a defective part combined with poor customer support), making single-label classification between `quality`, `service`, and `other` ambiguous.

## Limitations

- Star ratings are noisy sentiment labels, and neutral is usually the hardest class to define.
- Results apply to English reviews from one category (`Appliances`). Other products or sites may differ.
- Only exact duplicates (ignoring case and punctuation) are removed, not near-duplicates.
- Each negative review gets one topic, even if it mentions several problems.
- One person labelled the topics. Rare classes have few test examples, so their scores are uncertain.
- Topic scores are measured on reviews rated 1-2 stars. In the app, a review that the sentiment
  model wrongly calls non-negative gets no topic, so end-to-end performance is lower.
- Reviews longer than DistilBERT's length limit are cut off.
- Model scores shown in the app are not calibrated probabilities.

## Run it

Python 3.10 to 3.12 is suggested.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q

python download_data.py
python prepare_data.py sentiment
python train_baseline.py --task sentiment
streamlit run label_app.py         # hand-label
python prepare_data.py topics
python train_baseline.py --task topic
# Train DistilBERT with colab_train.ipynb
python evaluate.py --split val     # while tuning
python evaluate.py --split test    # final comparison
streamlit run app.py
```

To use a model in the app, create `models/chosen.json`:

```json
{"sentiment": "distilbert", "topic": "baseline"}
```

Only load model files that you created yourself.


https://github.com/user-attachments/assets/e4a547bc-67e6-42cf-bdfb-01ea76212eef


