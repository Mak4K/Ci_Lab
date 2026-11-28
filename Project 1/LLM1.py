import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# 1. Φόρτωση δεδομένων
df = pd.read_csv('../churn_data.csv')

# 2. Προεπεξεργασία Δεδομένων (Data Preprocessing)
# Αφαίρεση περιττής στήλης αναγνωριστικού
if 'customerID' in df.columns:
    df = df.drop('customerID', axis=1)

# Διόρθωση κενών διαστημάτων στη στήλη TotalCharges και μετατροπή σε numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# Κωδικοποίηση κατηγοριών και στόχου (Churn: Yes/No -> 1/0)
le = LabelEncoder()
for col in df.select_dtypes(include=['object', 'string']).columns:
    if col != 'Churn':
        df[col] = le.fit_transform(df[col])

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# Διαχωρισμός Χ (features) και y (target)
X = df.drop('Churn', axis=1)
y = df['Churn']

# 3. Train-Test Split (80/20, stratify για ισορροπία στις κλάσεις)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Κλίμακα χαρακτηριστικών (StandardScaler)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Εκπαίδευση μοντέλου Multilayer Perceptron (MLP)
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
mlp.fit(X_train_scaled, y_train)

# 6. Αξιολόγηση Μοντέλου
y_pred = mlp.predict(X_test_scaled)
y_proba = mlp.predict_proba(X_test_scaled)[:, 1]

print("--- Classification Report ---")
print(classification_report(y_test, y_pred))

print("--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

print(f"--- ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f} ---")
