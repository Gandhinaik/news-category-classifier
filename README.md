# 📰 NewsSense: AI News Category Classifier
Classifies news articles into **business, entertainment, politics, sport or tech** from a PDF or pasted text, using TF-IDF, Logistic Regression and Streamlit.

## Contents

[Features](#features) · [Workflow](#how-it-works) · [Results](#results) · [Run locally](#run-locally) · [Usage](#usage) · [Future work](#future-work)

## Features

- PDF upload and text input
- Example articles to try
- Predicted category with confidence scores
- Feedback on each prediction, including the influential words
- User feedback form
- Session history with CSV download

## Dataset

BBC full-text news dataset with 2,225 articles in five categories.

## How it works

```mermaid
flowchart LR
    A[PDF or text] --> B[Extract text] --> C[TF-IDF] --> D[Logistic Regression] --> E[Category and confidence]
```

Training steps:

1. Load the articles; the folder name is the category.
2. Encode the categories as numbers.
3. Split into training and test sets.
4. Convert text to TF-IDF features (5,000 terms, English stop words removed), fitted on training data only.
5. Train a Logistic Regression model.
6. Save the vectorizer, model and label encoder to `news_model.pkl`.

## Results

**Accuracy: 98.99%** (881 of 890 held-out articles)

| Category | Precision | Recall | F1-score | Test articles |
|---|---|---|---|---|
| Business | 1.00 | 0.99 | 0.99 | 204 |
| Entertainment | 1.00 | 0.98 | 0.99 | 155 |
| Politics | 0.98 | 0.99 | 0.99 | 167 |
| Sport | 0.99 | 1.00 | 0.99 | 204 |
| Tech | 0.99 | 0.99 | 0.99 | 160 |

Confusion matrix (rows are actual, columns are predicted):

| | Business | Entertainment | Politics | Sport | Tech |
|---|---|---|---|---|---|
| **Business** | 202 | 0 | 1 | 0 | 1 |
| **Entertainment** | 0 | 152 | 3 | 0 | 0 |
| **Politics** | 0 | 0 | 166 | 0 | 1 |
| **Sport** | 1 | 0 | 0 | 203 | 0 |
| **Tech** | 0 | 0 | 0 | 2 | 158 |

## Project structure

```
news-category-classifier/
├── lpp.py             # Streamlit app
├── news_model.pkl     # trained model
├── requirements.txt   # dependencies
└── README.md
```

## Run locally

```bash
git clone https://github.com/YOUR_USERNAME/news-category-classifier.git
cd news-category-classifier
pip install -r requirements.txt
streamlit run lpp.py --theme.base light --theme.primaryColor "#1d5fe0"
```

## Deploy

On [Streamlit Community Cloud](https://share.streamlit.io), select this repository and set the main file to `lpp.py`. Use the same Python and scikit-learn versions that you trained the model with.

## Usage

1. Choose an example, upload a PDF or paste an article.
2. Click **Predict Category**.
3. Read the result, confidence scores and feedback.
4. Send your own feedback, or download the history.

## Future work

- Compare Naive Bayes and Linear SVM with the current model.
- Store user feedback in a database.
- Add OCR for scanned PDFs.

## Limitations

- Every article is assigned to one of the five categories, even if it belongs to none of them.
- Scanned, image-only PDFs cannot be read.
- User feedback lasts only for the current session and does not retrain the model.

## Tech stack

Python, scikit-learn, pandas, Streamlit, pypdf, joblib
