# Fake News Detector

A machine learning model that classifies news articles as **fake** or **real** using natural language processing and classical ML techniques.

## Overview

This project uses TF-IDF vectorization and Logistic Regression to detect fake news based on article content. Built as a hands-on exploration of text classification, model evaluation, and deploying ML models as interactive demos.

## Dataset

- **Source:** [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (Kaggle, ISOT)
- **Size:** 44,898 articles (23,481 fake / 21,417 real)
- **License:** CC BY-NC-SA 4.0 (non-commercial use)
- **Note:** Due to file size limits, the dataset CSVs are not included in this repo. Download them from the [Kaggle link above](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) and place `Fake.csv` and `True.csv` in a `data/` folder before running `prepare.py`.

## Approach

1. **Preprocessing:** Combined article title and body text into a single content field. Deliberately excluded the `subject` and `date` columns after identifying they would cause **data leakage** — fake and real articles came from non-overlapping subject categories, which would let the model "cheat" by learning category names rather than actual content patterns.
2. **Feature extraction:** TF-IDF vectorization (5,000 features, English stop words removed).
3. **Model:** Logistic Regression (scikit-learn).
4. **Split:** 80% train / 20% test, stratified by label.

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 98.69% |
| Precision | 98.20% |
| Recall | 99.07% |
| F1 Score | 98.63% |

**Confusion Matrix:**
|              | Predicted Fake | Predicted Real |
|--------------|----------------|-----------------|
| Actual Fake  | 4618           | 78              |
| Actual Real  | 40             | 4244            |

**Note:** These results reflect strong performance *on this specific dataset*, where fake and real articles differ notably in source and writing style. Real-world generalization to unseen news sources would need further testing and is a known limitation of this dataset.

## Demo

A Streamlit app is included for live predictions — paste in an article's title/text and get an instant classification.

Run locally:
pip install -r requirements.txt
streamlit run app.py

## Live demo
https://jawad-fake-news-detector.streamlit.app/

## Tech Stack

- Python
- pandas, scikit-learn
- Streamlit (demo interface)

## Project Structure

fake-news-detector/
├── data/
│   ├── Fake.csv
│   ├── True.csv
│   └── prepared.csv
├── prepare.py
├── train.py
├── app.py
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
└── README.md

## Future Improvements

- Test on external/unseen news sources for generalization
- Try transformer-based models (e.g., DistilBERT) for comparison
- Add explainability (e.g., highlighting influential words in a prediction)
