import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, confusion_matrix
)

# 1. Load and prepare dataset
df = pd.read_csv("../churn_data.csv")

df = df.drop(columns=["customerID"], errors="ignore")

# Convert TotalCharges to numeric (blank values become NaN)
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

# Encode target
df["Churn"] = df["Churn"].astype(str).str.strip().map(
    {"Yes": 1, "No": 0}
)

df = df.dropna(subset=["Churn"])

X = df.drop(columns=["Churn"])
y = df["Churn"].astype(int)

# Identify numerical and categorical features
numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()

# 2. Split data before fitting preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Preprocessing pipelines

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 4. Define classifiers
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

# 5. Train and evaluate models
results = []

# Balanced sample weights for MLP
mlp_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # Apply balanced sample weights to MLP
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
    print(f"\n{name} Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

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

    print(f"\n{'=' * 45}")
    print(f"{name} - Classification Report")
    print("=" * 45)
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))

    # Feature importance for Random Forest
    if name == "Random Forest":
        # Get feature names after preprocessing
        feature_names = pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()

        # Get importance scores
        importances = pipeline.named_steps[
            "classifier"
        ].feature_importances_

        # Create sorted DataFrame
        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values(
            by="Importance", ascending=False
        )

        # Display top 15 features
        top_features = importance_df.head(15)

        print("\nTop 15 Random Forest Features:")
        print(top_features.to_string(index=False))

        # Plot feature importance
        plt.figure(figsize=(10, 7))

        plt.barh(
            top_features["Feature"][::-1],
            top_features["Importance"][::-1]
        )

        plt.xlabel("Feature Importance")
        plt.ylabel("Feature")
        plt.title("Top 15 Random Forest Feature Importances")
        plt.tight_layout()
        plt.show()

    # Keep the fitted pipeline for future inference
    models[name] = pipeline

# 6. Compare all models
comparison = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print("=" * 75)
print(comparison.round(4).to_string(index=False))

# 7. Example: inference with new data
# New categorical values and missing numerical values
# are handled by the fitted preprocessing pipeline.

# new_customers = pd.DataFrame([{
#     "gender": "Other",
#     "SeniorCitizen": 0,
#     "Partner": "Yes",
#     "Dependents": "No",
#     "tenure": np.nan,
#     "PhoneService": "Yes",
#     "MultipleLines": "No",
#     "InternetService": "NewService",
#     "OnlineSecurity": "No",
#     "OnlineBackup": "Yes",
#     "DeviceProtection": "No",
#     "TechSupport": "No",
#     "StreamingTV": "No",
#     "StreamingMovies": "No",
#     "Contract": "NewContract",
#     "PaperlessBilling": "Yes",
#     "PaymentMethod": "NewPayment",
#     "MonthlyCharges": 70.0,
#     "TotalCharges": np.nan
# }])

# for name in ["MLP", "SVM", "Random Forest"]:
#     prediction = models[name].predict(new_customers)
#     print(f"{name}: {'Churn' if prediction[0] == 1 else 'No Churn'}")
