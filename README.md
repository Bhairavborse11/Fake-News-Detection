# 🛡️ TruthLens AI – Fake News Detection System

## 📌 Project Overview

TruthLens AI is a Machine Learning and Natural Language Processing (NLP) based application designed to analyze news articles and predict whether the news is **Fake or Real**.

The application provides an easy-to-use interface built with Streamlit, allowing users to enter a news headline and article content and receive an AI-based prediction.

## 🎯 Project Objectives

- Detect potentially fake news using Machine Learning.
- Analyze news text using NLP techniques.
- Provide instant predictions.
- Display model confidence scores.
- Maintain a history of previous predictions.

## ✨ Features

- User-friendly Streamlit interface.
- Fake and Real news classification.
- News headline and content input.
- Model confidence score.
- Prediction history.
- Model performance dashboard.

## 🛠️ Technologies Used

- Python
- Machine Learning
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Logistic Regression
- Pandas
- Scikit-learn
- Streamlit
- Joblib

## ⚙️ Machine Learning Approach

The project uses:

1. **Text Preprocessing:** Preparing news text for analysis.
2. **TF-IDF Vectorization:** Converting text into numerical features.
3. **Logistic Regression:** Classifying news as Fake or Real.
4. **Model Evaluation:** Evaluating performance using test data.

## 📂 Project Structure

```text
Fake-News-Detection/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── Fake.csv
│   └── True.csv
│
└── model/
    ├── fake_news_model.pkl
    └── metrics.json
```

## 🚀 How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/Bhairavborse11/Fake-News-Detection.git
```

### Step 2: Open the Project Folder

```bash
cd Fake-News-Detection
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

### Step 5: Open in Browser

The application will open at:

```text
http://localhost:8501
```

## 📊 Model Performance

The application displays the model's test accuracy, dataset size and test sample count using the `metrics.json` file.

## ⚠️ Disclaimer

TruthLens AI provides Machine Learning-based predictions. It does not independently verify news or guarantee factual accuracy. Always cross-check information with reliable news sources.

## 👨‍💻 Developer

**Bhairav Borse**

BCA Student | Aspiring Data Science Professional

GitHub: https://github.com/Bhairavborse11

LinkedIn: https://www.linkedin.com/in/bhairav-borse-786a9038b

---

⭐ If you find this project useful, consider giving it a star on GitHub.
