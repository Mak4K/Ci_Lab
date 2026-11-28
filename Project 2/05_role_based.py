import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

# 1. Load and prepare dataset
df = pd.read_csv("../churn_data.csv")
TARGET = "Churn"

df = df.drop(columns=["customerID"], errors="ignore")
df = df.dropna(subset=[TARGET])

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(str).str.strip()

if set(y.unique()) == {"No", "Yes"}:
    y = y.map({"No": 0, "Yes": 1})
else:
    y = LabelEncoder().fit_transform(y)

# 2. Identify numerical and categorical features
num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

# 3. Create preprocessing pipeline
def preprocess(scale):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]

    if scale:
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols)
    ])

# 4. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 5. Define candidate models
models = {
    "MLP": (
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            max_iter=500,
            early_stopping=True,
            random_state=42
        ), True
    ),

    "SVM": (
        SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42
        ), True
    ),

    "Random Forest": (
        RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42
        ), False
    )
}

# 6. Train and evaluate models
results = []

for name, (model, scale) in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocess(scale)),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    })

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    print(f"\n=== {name} Confusion Matrix ===")
    print(cm)
    print("Rows: Actual | Columns: Predicted")
    print("TN  FP")
    print("FN  TP")

# 7. Display comparative results
results_df = pd.DataFrame(results)

print("\n=== Model Comparison ===")
print(results_df.to_string(index=False, float_format="%.4f"))
