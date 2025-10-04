# train.py
import pandas as pd
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import joblib

CSV_PATH = "data/heart_failure_clinical_records_dataset.csv"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "logreg_pipeline.joblib")

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    target = "DEATH_EVENT"
    X = df.drop(columns=[target])
    y = df[target]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="roc_auc")
    print("CV AUC scores:", cv_scores)
    print("CV AUC mean:", cv_scores.mean())

    joblib.dump(pipeline, MODEL_PATH)
    print("Saved model to:", MODEL_PATH)

if __name__ == "__main__":
    main()
