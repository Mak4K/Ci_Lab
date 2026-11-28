
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import resample
from sklearn.metrics import (accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay)

# 1. Load and prepare dataset
df = pd.read_csv("../churn_data.csv")
df = df.drop(columns=["customerID"], errors="ignore")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

X = df.drop(columns=["Churn"])
y = df["Churn"].map({"Yes": 1, "No": 0})

if y.isna().any():
    raise ValueError("Unexpected values in target column Churn.")

# Identify numerical and categorical features
num = X.select_dtypes(include=np.number).columns
cat = X.select_dtypes(exclude=np.number).columns

# 2. Train/test split
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Define preprocessing pipelines
def preprocess(scale):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ] + ([("scaler", StandardScaler())] if scale else []))

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric, num),
        ("cat", categorical, cat)
    ])

# 4. Define models
models = {
    "MLP": (MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="relu",
        solver="adam", alpha=0.0001, max_iter=500,
        early_stopping=True, random_state=42
    ), True),

    "SVM": (SVC(
        kernel="rbf", C=1.0, gamma="scale",
        probability=True, random_state=42
    ), True),

    "Random Forest": (RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    ), False)
}

results = []

# 5. Train and evaluate models
for name, (model, scale) in models.items():
    prep = preprocess(scale)

    X_train = prep.fit_transform(X_tr)
    X_test = prep.transform(X_te)

    # Random Oversampling on training data only
    train_data = pd.DataFrame(X_train.toarray()
        if hasattr(X_train, "toarray") else X_train)
    train_data["target"] = y_tr.to_numpy()

    majority = train_data[train_data.target == 0]
    minority = train_data[train_data.target == 1]

    minority_up = resample(
        minority, replace=True, n_samples=len(majority),
        random_state=42
    )

    balanced = pd.concat([majority, minority_up])
    X_bal = balanced.drop(columns="target")
    y_bal = balanced["target"]

    model.fit(X_bal, y_bal)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    scores = {
        "Model": name,
        "Accuracy": accuracy_score(y_te, pred),
        "Precision": precision_score(y_te, pred, zero_division=0),
        "Recall": recall_score(y_te, pred, zero_division=0),
        "F1": f1_score(y_te, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_te, proba)
    }
    results.append(scores)

    print(f"\n===== {name} =====")
    print(classification_report(y_te, pred, zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(y_te, pred))
    print("ROC-AUC:", round(scores["ROC-AUC"], 4))

    ConfusionMatrixDisplay.from_predictions(y_te, pred)
    plt.title(f"{name} - Confusion Matrix")
    plt.show()

# 6. Compare all models
comparison = pd.DataFrame(results).set_index("Model")
print("\n===== MODEL COMPARISON =====")
print(comparison.round(4))

comparison.plot(kind="bar", figsize=(11, 5))
plt.title("Customer Churn - Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
