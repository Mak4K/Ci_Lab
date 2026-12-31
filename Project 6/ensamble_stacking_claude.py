import pathlib
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    make_scorer, precision_recall_curve, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, cross_validate, train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

RS = 42

# 1. Data preparation (χωρίς fit σε όλο το dataset)
path = pathlib.Path(__file__).resolve().parent.parent / "churn_data.csv"
df = pd.read_csv(path)

X = df[["InternetService", "Contract", "TotalCharges"]].copy()
y = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)

X["InternetService"] = X["InternetService"].map({"No": 0, "DSL": 1, "Fiber optic": 2})
X["Contract"] = X["Contract"].map({"Month-to-month": 0, "One year": 1, "Two year": 2})
X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RS
)


def prep(model):
    """Imputer και scaler μέσα στο pipeline: fit μόνο στο training fold."""
    return make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler(), model)


# 2. FCM-PSO classifier (ίδιος με το P5)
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
        lower, upper = np.full(21, -2.0), np.full(21, 2.0)
        lower[-1], upper[-1] = 1.0, 10.0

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
                loss = -np.mean(weights * (y * np.log(prob) + (1 - y) * np.log(1 - prob)))
                if loss < personal_scores[i]:
                    personal_scores[i], personal[i] = loss, p.copy()
                if loss < best_score:
                    best_score, best = loss, p.copy()
            velocities = (0.7 * velocities
                          + 1.5 * rng.random(particles.shape) * (personal - particles)
                          + 1.5 * rng.random(particles.shape) * (best - particles))
            particles = np.clip(particles + velocities, lower, upper)

        self.best_particle_ = best
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.predict_fcm(np.asarray(X), self.best_particle_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# 3. Base learners (όλα σε pipeline)
base = {
    "FCM-PSO": prep(FCM_PSO(n_particles=40, n_iterations=60, random_state=RS)),
    "MLP": prep(MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=RS)),
    "SVM": prep(SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RS)),
    "Random Forest": prep(RandomForestClassifier(n_estimators=200, max_depth=6,
                                                 class_weight="balanced", random_state=RS)),
}

# 4. Stacking ensemble (ο StackingClassifier κάνει τα OOF εσωτερικά)
inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
stack = StackingClassifier(
    estimators=list(base.items()),
    final_estimator=LogisticRegression(class_weight="balanced", max_iter=1000),
    cv=inner_cv,
    stack_method="predict_proba",
    n_jobs=-1,
)

models = {
    **base,
    "Stacking": stack,
}

# 5. Αξιολόγηση
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)


def best_f1_threshold(y_true, proba):
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return thr[np.argmax(f1[:-1])]


def evaluate(est):
    # (α) OOF πιθανότητες στο training set → threshold (το test δεν αγγίζεται)
    oof = cross_val_predict(est, X_train, y_train, cv=outer_cv,
                            method="predict_proba")[:, 1]
    thr = best_f1_threshold(y_train, oof)
    # (β) CV στο training set: μέση τιμή ± τυπική απόκλιση με το ίδιο threshold.
    # Σημείωση: επειδή το thr επιλέγεται από τις ίδιες OOF προβλέψεις, το CV F1 είναι ελαφρώς αισιόδοξο.
    f1_at_thr = make_scorer(lambda yt, yp: f1_score(yt, (yp >= thr).astype(int)),
                            response_method="predict_proba")
    cv_res = cross_validate(est, X_train, y_train, cv=outer_cv,
                            scoring={"f1": f1_at_thr, "roc_auc": "roc_auc"})
    # (γ) Fit στο πλήρες training set, χρόνος, και ένα μόνο test
    t0 = time.perf_counter()
    est.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0
    proba = est.predict_proba(X_test)[:, 1]
    pred = (proba >= thr).astype(int)
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, proba),
        "CV F1 (mean±std)": f"{cv_res['test_f1'].mean():.4f} ± {cv_res['test_f1'].std():.4f}",
        "CV AUC (mean±std)": f"{cv_res['test_roc_auc'].mean():.4f} ± {cv_res['test_roc_auc'].std():.4f}",
        "Threshold": thr,
        "Fit time (s)": fit_time,
        "pred": pred,
        "proba": proba,
    }


results = {name: evaluate(est) for name, est in models.items()}

# 6. Εκτύπωση
table = pd.DataFrame(results).T.drop(columns=["pred", "proba"])
print("\nMODEL COMPARISON (test set, 1 τρέξιμο)")
print(table.to_string(float_format=lambda x: f"{x:.4f}"))

stack_res = results["Stacking"]
print("\nSTACKING: CONFUSION MATRIX (test)")
print(confusion_matrix(y_test, stack_res["pred"]))

print("\nSTACKING: CLASSIFICATION REPORT (test)")
print(classification_report(y_test, stack_res["pred"], digits=4))

print("\nMETA-LEARNER COEFFICIENTS")
for name, coef in zip(base.keys(), stack.final_estimator_.coef_[0]):
    print(f"{name:15s}: {coef:+.4f}")
print(f"Intercept: {stack.final_estimator_.intercept_[0]:+.4f}")