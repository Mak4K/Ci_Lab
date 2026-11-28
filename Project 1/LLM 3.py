import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


# 1. Load dataset
df = pd.read_csv("../churn_data.csv")
target = "Churn"
X = df.drop(columns=[target])
y = df[target]

# 2. Encode target if categorical
if y.dtype == "object":
    y = y.str.strip().map({"Yes": 1, "No": 0}) if set(y.dropna().unique()) <= {"Yes", "No"} else pd.factorize(y)[0]

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Preprocessing
num = X.select_dtypes(include="number").columns
cat = X.select_dtypes(exclude="number").columns

prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"),
                          StandardScaler()), num),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), cat)
])

# 5. MLP pipeline
model = make_pipeline(
    prep,
    MLPClassifier(hidden_layer_sizes=(64, 32),
                  max_iter=300, random_state=42)
)

# 6. Train and predict
model.fit(X_train, y_train)
pred = model.predict(X_test)

# 7. Evaluation

print("\n=== Test metrics ===")
print(classification_report(y_test, pred, digits=4, zero_division=0))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print("ROC-AUC:", round(roc_auc_score(
    (y_test == "Yes").astype(int), model.predict_proba(X_test)[:, list(model.classes_).index("Yes")]
), 4))


print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("F1-score:", round(f1_score(y_test, pred, pos_label="Yes", zero_division=0), 4))
 