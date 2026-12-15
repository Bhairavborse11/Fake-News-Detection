# Fake News Detection System

## Project Overview
A Machine Learning and Natural Language Processing (NLP) based web application that predicts whether a given news article is Fake or True.

## Technologies Used
- Python
- Machine Learning
- Natural Language Processing (NLP)
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Streamlit

## Dataset
- Fake.csv
- True.csv
- Total Records: 39,105
- Test Samples: 7,821

## Model Performance
- Model: Logistic Regression
- Feature Extraction: TF-IDF
- Test Accuracy: 99.02%

## Features
- News article input
- Fake or True prediction
- Input validation
- Model performance information

## Project Structure
- app.py
- train_model.py
- requirements.txt
- data/
- model/
- README.md

## How to Run

1. Install dependencies:

   pip install -r requirements.txt

2. Run the application:

   python -m streamlit run app.py

3. Open the local URL shown in the terminal.

## Disclaimer
This project provides predictions based on a trained machine learning model. Its output should not be treated as independent verification of news.