
import pathlib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

# 1. Data preparation
path = pathlib.Path(__file__).resolve().parent.parent / "churn_data.csv"
df = pd.read_csv(path)

X = df[["InternetService", "Contract", "TotalCharges"]].copy()
y = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)

X["InternetService"] = X["InternetService"].map(
    {"No": 0, "DSL": 1, "Fiber optic": 2}
)
X["Contract"] = X["Contract"].map(
    {"Month-to-month": 0, "One year": 1, "Two year": 2}
)
X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

imputer = SimpleImputer(strategy="median")
scaler = MinMaxScaler()

X_train = scaler.fit_transform(imputer.fit_transform(X_train))
X_test = scaler.transform(imputer.transform(X_test))

# 2. Models
models = {
    "Bagging (RF tuned)": RandomForestClassifier(
        n_estimators=300, max_depth=6,
        class_weight="balanced", random_state=42
    ),
    "Bagging (MLP)": BaggingClassifier(
        estimator=MLPClassifier(
            hidden_layer_sizes=(32, 16),
            max_iter=300, random_state=42
        ),
        n_estimators=10, random_state=42
    )
}

# 3. Training, threshold optimization and evaluation
results = {
    "MLP (P4)": [0.7424, 0.5096, 0.7781, 0.6159, 0.8319],
    "SVM (P4)": [0.7367, 0.5026, 0.7781, 0.6107, 0.7939],
    "Random Forest (P4)": [0.7303, 0.4921, 0.5027, 0.4974, 0.7610],
    "Sugeno ANFIS (P4)": [0.7594, 0.5330, 0.7567, 0.6254, 0.8357],
    "FCM-PSO (P5)": [0.7715, 0.5516, 0.7433, 0.6333, 0.8253],
    "Stacking Ensemble (P6)": [0.7771, 0.5638, 0.7086, 0.6280, 0.8335]
}

thresholds = np.linspace(0.01, 0.99, 991)

for name, model in models.items():
    model.fit(X_train, y_train)

    train_prob = model.predict_proba(X_train)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    best_threshold = max(
        thresholds,
        key=lambda t: f1_score(
            y_train, (train_prob >= t).astype(int)
        )
    )

    test_pred = (test_prob >= best_threshold).astype(int)

    metrics = [
        accuracy_score(y_test, test_pred),
        precision_score(y_test, test_pred, zero_division=0),
        recall_score(y_test, test_pred, zero_division=0),
        f1_score(y_test, test_pred, zero_division=0),
        roc_auc_score(y_test, test_prob)
    ]

    results[name] = metrics

    print(f"\n{'=' * 55}")
    print(name)
    print(f"Optimal F1 threshold: {best_threshold:.4f}")
    print(f"Training F1: {f1_score(y_train, (train_prob >= best_threshold).astype(int)):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_test, test_pred,
        target_names=["No Churn", "Churn"], digits=4
    ))

# 4. Model comparison
comparison = pd.DataFrame.from_dict(
    results, orient="index",
    columns=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
)

print("\n" + "=" * 85)
print("MODEL COMPARISON")
print("=" * 85)
print(comparison.to_string(float_format=lambda x: f"{x:.4f}"))
