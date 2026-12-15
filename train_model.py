
import pandas as pd
import joblib
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project folders
BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MODEL_DIR = BASE / "model"

MODEL_DIR.mkdir(exist_ok=True)

print("Loading Dataset...")

# Load CSV files
fake = pd.read_csv(DATA / "Fake.csv")
real = pd.read_csv(DATA / "True.csv")

# Add labels
fake["label"] = "FAKE"
real["label"] = "REAL"

# Combine datasets
df = pd.concat([fake, real], ignore_index=True)

# Remove missing data
df = df.dropna(subset=["text"])

# Combine title and text
df["content"] = (
    df["title"].fillna("").astype(str)
    + " "
    + df["text"].astype(str)
)

df = df.drop_duplicates(subset=["content"])

X = df["content"]
y = df["label"]

print("Total News:", len(df))
print("Training Started...")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create ML Pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            max_features=50000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(max_iter=1000)
    )
])

# Train model
model.fit(X_train, y_train)

print("Training Completed!")

# Predictions
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

# Classification report
report = classification_report(
    y_test,
    predictions,
    output_dict=True
)

# Confusion matrix
matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["FAKE", "REAL"]
)

# Save trained model
joblib.dump(
    model,
    MODEL_DIR / "fake_news_model.pkl"
)

# Save performance metrics
metrics = {
    "accuracy": float(accuracy),
    "report": report,
    "confusion_matrix": matrix.tolist(),
    "test_size": int(len(y_test)),
    "dataset_size": int(len(df))
}

with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# Display results
print("\n========== MODEL RESULTS ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(matrix)

print("\nModel Saved Successfully!")
print("Check your model folder.")

