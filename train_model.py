"""Train and evaluate customer churn classification models."""
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "customer_churn.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(DATA_PATH)
    print("Dataset shape:", df.shape)
    print("\\nMissing values:\\n", df.isna().sum())

    # Remove identifier; imputation and encoding are handled in the pipeline.
    X = df.drop(columns=["customer_id", "churn"])
    y = df["churn"].astype(int)

    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    numeric = X.select_dtypes(exclude=["object"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            class_weight="balanced", random_state=42
        )
    }

    results = []
    fitted = {}
    for name, classifier in candidates.items():
        model = Pipeline([("preprocess", preprocess), ("classifier", classifier)])
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        scores = {
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities)
        }
        results.append(scores)
        fitted[name] = model
        print(f"\\n{name}\\n", classification_report(y_test, predictions, zero_division=0))
        print(scores)

    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    results_df.to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    best_name = results_df.iloc[0]["model"]
    best_model = fitted[best_name]
    joblib.dump(best_model, MODEL_DIR / "best_churn_model.joblib")

    best_predictions = best_model.predict(X_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, best_predictions, ax=ax, cmap="Blues")
    ax.set_title(f"Confusion Matrix – {best_name}")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    with open(REPORT_DIR / "model_metrics.txt", "w", encoding="utf-8") as f:
        f.write("Model comparison (higher is better for all listed metrics):\\n")
        f.write(results_df.to_string(index=False))
        f.write(f"\\n\\nSelected model: {best_name}\\n")
    print("\\nBest model:", best_name)
    print("Saved model and evaluation outputs.")

if __name__ == "__main__":
    main()
