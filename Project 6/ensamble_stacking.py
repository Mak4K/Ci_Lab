import pathlib
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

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
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)

imputer = SimpleImputer(strategy="median")
scaler = MinMaxScaler()

X_train = scaler.fit_transform(imputer.fit_transform(X_train))
X_test = scaler.transform(imputer.transform(X_test))

# 2. FCM-PSO classifier
from sklearn.base import BaseEstimator, ClassifierMixin

class FCM_PSO(ClassifierMixin, BaseEstimator):
    def __init__(self, n_particles=40, n_iterations=60, random_state=42):
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.random_state = random_state

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def predict_fcm(self, X, p):
        W = p[:16].reshape(4, 4).copy()
        np.fill_diagonal(W, 0)
        bias, slope = p[16:20], p[20]
        state = np.column_stack([X, np.full(len(X), 0.5)])

        for _ in range(5):
            state = self.sigmoid(slope * (state @ W + bias))
            state[:, :3] = X

        return np.clip(state[:, 3], 1e-7, 1 - 1e-7)

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        X, y = np.asarray(X), np.asarray(y)
        lower, upper = np.full(21, -2.), np.full(21, 2.)
        lower[-1], upper[-1] = 1., 10.

        particles = rng.uniform(lower, upper, (self.n_particles, 21))
        velocities = np.zeros_like(particles)
        personal = particles.copy()
        personal_scores = np.full(self.n_particles, np.inf)
        best, best_score = None, np.inf

        weights = np.where(y == 1, len(y) / (2 * y.sum()),
                           len(y) / (2 * (len(y) - y.sum())))

        for _ in range(self.n_iterations):
            for i, p in enumerate(particles):
                prob = self.predict_fcm(X, p)
                loss = -np.mean(weights * (
                    y * np.log(prob) + (1-y) * np.log(1-prob)
                ))

                if loss < personal_scores[i]:
                    personal_scores[i], personal[i] = loss, p.copy()
                if loss < best_score:
                    best_score, best = loss, p.copy()

            velocities = (
                0.7 * velocities
                + 1.5 * rng.random(particles.shape) * (personal-particles)
                + 1.5 * rng.random(particles.shape) * (best-particles)
            )
            particles = np.clip(particles + velocities, lower, upper)

        self.best_particle_ = best
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.predict_fcm(np.asarray(X), self.best_particle_)
        return np.column_stack([1-p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# 3. Base models
models = {
    "FCM-PSO": FCM_PSO(n_particles=40, n_iterations=60),
    "MLP": MLPClassifier(hidden_layer_sizes=(32, 16),
                         max_iter=500, random_state=42),
    "SVM": SVC(kernel="rbf", probability=True,
               class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=6,
        class_weight="balanced", random_state=42
    )
}

# 4. Out-of-fold predictions
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros((len(X_train), len(models)))

for j, model in enumerate(models.values()):
    for train_idx, val_idx in cv.split(X_train, y_train):
        model_fold = model.__class__(**model.get_params())
        model_fold.fit(X_train[train_idx], y_train.iloc[train_idx])
        oof[val_idx, j] = model_fold.predict_proba(
            X_train[val_idx]
        )[:, 1]

# 5. Meta-learner
meta = LogisticRegression(class_weight="balanced", random_state=42)
meta.fit(oof, y_train)

train_prob = meta.predict_proba(oof)[:, 1]
thresholds = np.linspace(0.01, 0.99, 991)
best_threshold = max(
    thresholds,
    key=lambda t: f1_score(y_train, (train_prob >= t).astype(int))
)

# 6. Refit base models and predict test set
for model in models.values():
    model.fit(X_train, y_train)

test_base = np.column_stack([
    model.predict_proba(X_test)[:, 1] for model in models.values()
])

test_prob = meta.predict_proba(test_base)[:, 1]
test_pred = (test_prob >= best_threshold).astype(int)

# 7. Final results
print(f"\nOptimal F1 threshold: {best_threshold:.4f}")
print(f"Training OOF F1: {f1_score(y_train, (train_prob >= best_threshold).astype(int)):.4f}")

print("\nMETA-LEARNER COEFFICIENTS")
for name, coef in zip(models.keys(), meta.coef_[0]):
    print(f"{name:15s}: {coef:+.4f}")
print(f"Intercept: {meta.intercept_[0]:+.4f}")

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, test_pred))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, test_pred, digits=4))

results = {
    "MLP (P4)": [0.7424, 0.5096, 0.7781, 0.6159, 0.8319],
    "SVM (P4)": [0.7367, 0.5026, 0.7781, 0.6107, 0.7939],
    "Random Forest (P4)": [0.7303, 0.4921, 0.5027, 0.4974, 0.7610],
    "Sugeno ANFIS (P4)": [0.7594, 0.5330, 0.7567, 0.6254, 0.8357],
    "FCM-PSO (P5)": [0.7715, 0.5516, 0.7433, 0.6333, 0.8253],
    "Stacking Ensemble (P6)": [
        accuracy_score(y_test, test_pred),
        precision_score(y_test, test_pred, zero_division=0),
        recall_score(y_test, test_pred, zero_division=0),
        f1_score(y_test, test_pred, zero_division=0),
        roc_auc_score(y_test, test_prob)
    ]
}

comparison = pd.DataFrame.from_dict(
    results, orient="index",
    columns=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
)

print("\nMODEL COMPARISON")
print(comparison.to_string(float_format=lambda x: f"{x:.4f}"))
