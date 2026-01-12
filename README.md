# Fake News Detection — NLP-Based Text Classification System

## Overview

This project implements an end-to-end **Fake News Detection** system using classical Natural Language Processing (NLP) and machine learning techniques. The goal is to automatically classify news articles as **real** or **fake** based on textual content, following a clean, reproducible, and evaluation-driven ML workflow suitable for production-oriented experimentation.

The solution demonstrates strong fundamentals in text preprocessing, feature engineering, supervised learning, and model evaluation.

---

## Problem Statement

The rapid spread of misinformation across digital platforms makes it critical to automatically assess the credibility of news content. This project addresses the problem by transforming raw news article metadata into numerical representations and training a supervised classifier to distinguish between real and fake news articles.

---

## Dataset Description

Each record in the dataset contains the following fields:

* **id** — Unique identifier for a news article
* **title** — Title of the news article
* **author** — Author of the article
* **text** — Full or partial article text
* **label** — Target variable

  * `1` → Fake news
  * `0` → Real news

Dataset size: **20,800 articles**

---

## Key Capabilities

* Text preprocessing with normalization, stopword removal, and stemming
* Feature extraction using **TF-IDF Vectorization**
* Binary classification using **Logistic Regression**
* Stratified train-test split to preserve class distribution
* High training and test accuracy with minimal overfitting
* Single-sample inference for real-time prediction

---

## Technology Stack

* **Python** — Core programming language
* **NumPy / Pandas** — Data manipulation and analysis
* **NLTK** — Stopword handling and stemming
* **scikit-learn** — Feature extraction, model training, and evaluation

---

## Data Preprocessing Pipeline

1. Handle missing values by replacing nulls with empty strings
2. Merge relevant text fields (author + title) into a single feature
3. Remove non-alphabetic characters using regular expressions
4. Convert text to lowercase and tokenize
5. Remove English stopwords
6. Apply **Porter Stemming** to normalize word forms
7. Convert cleaned text into numerical features using **TF-IDF**

---

## Model Architecture

* **Algorithm:** Logistic Regression
* **Feature Representation:** TF-IDF vectors
* **Vocabulary Size:** ~17,000 features
* **Train/Test Split:** 80% / 20% (stratified)

---

## Training & Evaluation

* **Training Accuracy:** ~98.6%
* **Test Accuracy:** ~97.9%

Evaluation was performed using accuracy as the primary metric, ensuring consistent performance on unseen data.

---

## Project Structure

```
├── notebook.ipynb        # End-to-end implementation
├── data/
│   └── news.csv          # Dataset
├── requirements.txt      # Dependencies
└── README.md             # Project documentation
```

---

## How to Run

1. Install dependencies:

   ```bash
   pip install numpy pandas nltk scikit-learn
   ```
2. Download NLTK stopwords:

   ```python
   import nltk
   nltk.download('stopwords')
   ```
3. Run the notebook or script to:

   * Preprocess the dataset
   * Train the model
   * Evaluate performance
   * Test predictions on new samples

---

## Engineering Focus

This project demonstrates:

* Practical NLP preprocessing for noisy real-world text
* Feature engineering using statistical text representations
* Model evaluation with attention to generalization
* Clean separation between data preparation, modeling, and inference
* Strong baseline modeling before moving to deep learning approaches

---

## Future Enhancements

* Include full article text instead of title + author only
* Use n-grams for richer contextual representation
* Apply advanced classifiers (Linear SVM, XGBoost)
* Introduce deep learning models (LSTM, Transformers)
* Expose predictions through a REST API

---

*This project is intended for portfolio presentation and machine learning engineering evaluation.*
