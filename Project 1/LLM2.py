import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

SEED = 42
PATH = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\PC\PycharmProjects\PythonProject\churn_data.csv"

# 1. Φόρτωση + εντοπισμός στόχου
df = pd.read_csv(PATH)
target = sys.argv[2] if len(sys.argv) > 2 else next(
    c for c in df.columns if "churn" in c.lower() or "exited" in c.lower())
print("Shape:", df.shape, "| Target:", target)

# 2. Καθαρισμός
y = df.pop(target)
if not pd.api.types.is_numeric_dtype(y):
    y = y.astype(str).str.strip().str.lower().map(
        {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0})
y = y.astype(int)

X = df.drop(columns=[c for c in df if df[c].nunique() == len(df)
                     or c.lower() in ("id", "customerid", "customer_id", "rownumber")])
for c in X.columns:  # αριθμοί αποθηκευμένοι ως κείμενο (π.χ. TotalCharges)
    if not pd.api.types.is_numeric_dtype(X[c]):
        conv = pd.to_numeric(X[c], errors="coerce")
        if conv.notna().mean() > 0.9:
            X[c] = conv

num = X.select_dtypes(include=np.number).columns.tolist()
cat = [c for c in X.columns if c not in num]
print("Numeric:", num, "\nCategorical:", cat, "\nClass balance:\n", y.value_counts(normalize=True))

# 3. Preprocessing + MLP
model = Pipeline([
    ("prep", ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), cat)])),
    ("mlp", MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
                          alpha=1e-3, max_iter=1000, random_state=SEED)),
])

# 4. Split, εκπαίδευση, αξιολόγηση
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
model.fit(X_tr, y_tr)
pred, proba = model.predict(X_te), model.predict_proba(X_te)[:, 1]

print("\n=== Test metrics ===")
print(classification_report(y_te, pred, digits=4, zero_division=0))
print("Confusion matrix:\n", confusion_matrix(y_te, pred))
print("ROC-AUC:", round(roc_auc_score(y_te, proba), 4))

# 5. Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
f1 = cross_val_score(model, X, y, cv=cv, scoring="f1")
print(f"\n5-fold CV F1: {f1.mean():.4f} ± {f1.std():.4f}")