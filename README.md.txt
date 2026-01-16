# Customer Support Ticket Classification

A machine learning project to classify customer support tickets into predefined categories using NLP techniques.

## Overview
This project builds a text classification model using ticket subject and description to predict the ticket type. It demonstrates a complete NLP workflow including data cleaning, feature extraction, model training, and evaluation.

## Tech Stack
- Python
- Jupyter Notebook
- scikit-learn
- NLTK
- Pandas, NumPy

## Dataset
Used columns:
- Ticket Subject
- Ticket Description
- Ticket Type (target)

Rows with missing values in these columns were removed. Other columns were not used.

## Preprocessing
- Lowercasing text
- Removing punctuation and numbers
- Stopword removal using NLTK
- Combining subject and description into a single text feature

## Feature Extraction
- TF-IDF Vectorization
- Unigrams and bigrams

## Model
- Logistic Regression (baseline model)
- Class-weighted to handle imbalance

## Evaluation
- Accuracy
- Precision, Recall, F1-score
- Confusion Matrix

Model performance is limited due to semantic overlap between ticket categories, reflecting a common real-world NLP challenge.

## Project Structure
├── customer_ticket_classification.ipynb
├── ticket_classifier_model.pkl
├── tfidf_vectorizer.pkl
└── README.md

