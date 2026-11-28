
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix
)

# 1. Load and prepare dataset
df = pd.read_csv("../churn_data.csv")

df = df.drop(columns=["customerID"], errors="ignore")

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Encode target
df["Churn"] = df["Churn"].astype(str).str.strip().map(
    {"Yes": 1, "No": 0}
)

df = df.dropna(subset=["Churn"])

# Select only the Top-3 features
selected_features = [
    "TotalCharges",
    "tenure",
    "MonthlyCharges"
]

X = df[selected_features]
y = df["Churn"].astype(int)

# 2. Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Numerical preprocessing
# Imputer and scaler are fitted ONLY on training data
preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 4. Define classifiers with balanced class weights
models = {
    "MLP": MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=500,
        random_state=42,
        early_stopping=False
    ),

    "SVM": SVC(
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

# 5. Calculate balanced sample weights for MLP
mlp_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# 6. Train and evaluate models
results = []

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # MLP uses balanced sample weights
    if name == "MLP":
        pipeline.fit(
            X_train, y_train,
            classifier__sample_weight=mlp_weights
        )
    else:
        pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # Confusion Matrix
    print(f"\n{name} Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

    # Classification Report
    print(f"\n{'=' * 45}")
    print(f"{name} - Classification Report")
    print("=" * 45)

    print(classification_report(
        y_test, y_pred,
        labels=[0, 1],
        target_names=["No Churn", "Churn"],
        zero_division=0
    ))

    # Evaluation metrics
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    })

    # Save fitted pipeline
    models[name] = pipeline

# 7. Final model comparison
comparison = pd.DataFrame(results)

print("\n" + "=" * 75)
print("MODEL COMPARISON - TOP 3 FEATURES")
print("=" * 75)

print(comparison.round(4).to_string(index=False))
