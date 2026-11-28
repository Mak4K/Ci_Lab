import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score, f1_score, \
    precision_score, recall_score

# 1. Load dataset
df = pd.read_csv("../churn_data.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.drop(columns=["customerID"], errors="ignore")

X = df.drop(columns=["Churn"])
y = df["Churn"].str.strip().map({"Yes": 1, "No": 0})

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Preprocessing
num = X.select_dtypes(include="number").columns
cat = X.select_dtypes(exclude="number").columns

prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"),
                          StandardScaler()), num),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), cat)
])

# 4. Define models
models = {
    "MLP": MLPClassifier(hidden_layer_sizes=(64, 32),
                         max_iter=300, random_state=42),
    "SVM": SVC(kernel="rbf", probability=True, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced"
    )
}

# 5. Train and evaluate
results = []

for name, clf in models.items():
    model = make_pipeline(prep, clf)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    print("\n==========", name, "==========")
    print(classification_report(y_test, pred, digits=4, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    auc = roc_auc_score(y_test, proba)
    print("ROC-AUC:", round(auc, 4))

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": auc
    })

# 6. Compare models
print("\n========== MODEL COMPARISON ==========")
print(pd.DataFrame(results).round(4).to_string(index=False))
