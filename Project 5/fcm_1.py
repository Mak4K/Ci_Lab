import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)

DATA_PATH = "../DUTH/churn_data.csv"
FEATURES = ["InternetService", "Contract", "TotalCharges"]
TARGET = "Churn"
RANDOM_STATE = 42

# Project 4 benchmark values supplied in the assignment.
BENCHMARKS = {
    "MLP": (0.7424, 0.5096, 0.7781, 0.6159, 0.8319),
    "SVM": (0.7367, 0.5026, 0.7781, 0.6107, 0.7939),
    "Random Forest": (0.7303, 0.4921, 0.5027, 0.4974, 0.7610),
    "Sugeno ANFIS": (0.7594, 0.5330, 0.7567, 0.6254, 0.8357),
}


def prepare_data(path=DATA_PATH):
    df = pd.read_csv(path)

    # Map categories explicitly to the requested domain order.
    df["Contract"] = df["Contract"].map({
        "Month-to-month": 0, "One year": 1, "Two year": 2
    })
    df["InternetService"] = df["InternetService"].map({
        "No": 0, "DSL": 1, "Fiber optic": 2
    })

    # TotalCharges is often stored as text and may contain blank strings.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    y = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    X = df[FEATURES].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Fit preprocessing on training data only.
    imputer = SimpleImputer(strategy="median")
    scaler = MinMaxScaler()

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return (
        X_train.astype(float), X_test.astype(float),
        y_train.to_numpy(dtype=int), y_test.to_numpy(dtype=int)
    )


def sigmoid(z):
    # Numerically stable sigmoid.
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


class FCMPSOClassifier:

    def __init__(self, n_particles=40, n_iterations=80, steps=5,
                 c1=1.5, c2=1.5, random_state=42):
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.steps = steps
        self.c1 = c1
        self.c2 = c2
        self.rng = np.random.default_rng(random_state)

    def _probabilities(self, X, theta):
        weights = theta[:3]
        bias = theta[3]
        slope = np.exp(theta[4])  # optimize log-slope; slope remains positive

        # X concepts remain clamped at their observed values at every step.
        # Initialize C4 at 0.5 and perform the specified five FCM updates.
        a4 = np.full(X.shape[0], 0.5, dtype=float)
        drive = X @ weights + bias
        for _ in range(self.steps):
            a4 = sigmoid(slope * (a4 + drive))
        return a4

    def _weighted_bce(self, X, y, theta):
        p = np.clip(self._probabilities(X, theta), 1e-8, 1 - 1e-8)
        n_pos = max(np.sum(y == 1), 1)
        n_neg = max(np.sum(y == 0), 1)
        # Balanced class weights, computed from the training labels only.
        w_pos = len(y) / (2.0 * n_pos)
        w_neg = len(y) / (2.0 * n_neg)
        sample_weights = np.where(y == 1, w_pos, w_neg)
        loss = -np.mean(sample_weights * (y * np.log(p) + (1-y) * np.log(1-p)))
        return float(loss)

    def fit(self, X, y):
        # theta = [w_C1C4, w_C2C4, w_C3C4, bias, log(slope)]
        # First three weights are constrained to [-1,1]; bias/log-slope
        # are bounded too to prevent pathological numerical behavior.
        lower = np.array([-1, -1, -1, -5, np.log(0.1)], dtype=float)
        upper = np.array([ 1,  1,  1,  5, np.log(10.0)], dtype=float)
        dim = len(lower)

        positions = self.rng.uniform(lower, upper, size=(self.n_particles, dim))
        velocities = self.rng.uniform(-0.2, 0.2, size=(self.n_particles, dim))
        pbest = positions.copy()
        pbest_cost = np.array([self._weighted_bce(X, y, p) for p in positions])
        g_idx = int(np.argmin(pbest_cost))
        gbest = pbest[g_idx].copy()
        gbest_cost = float(pbest_cost[g_idx])

        for iteration in range(self.n_iterations):
            inertia = 0.9 - (0.9 - 0.4) * iteration / max(self.n_iterations - 1, 1)
            r1 = self.rng.random((self.n_particles, dim))
            r2 = self.rng.random((self.n_particles, dim))
            velocities = (
                inertia * velocities
                + self.c1 * r1 * (pbest - positions)
                + self.c2 * r2 * (gbest - positions)
            )
            velocities = np.clip(velocities, -0.5, 0.5)
            positions = np.clip(positions + velocities, lower, upper)

            costs = np.array([self._weighted_bce(X, y, p) for p in positions])
            improved = costs < pbest_cost
            pbest[improved] = positions[improved]
            pbest_cost[improved] = costs[improved]

            idx = int(np.argmin(pbest_cost))
            if pbest_cost[idx] < gbest_cost:
                gbest = pbest[idx].copy()
                gbest_cost = float(pbest_cost[idx])

            if (iteration + 1) % 10 == 0:
                print(f"PSO iteration {iteration+1:02d}/{self.n_iterations} "
                      f"| best weighted BCE={gbest_cost:.6f}")

        self.theta_ = gbest
        self.train_probabilities_ = self._probabilities(X, self.theta_)

        # Select F1-optimal threshold strictly on training predictions.
        thresholds = np.linspace(0.05, 0.95, 181)
        scores = [f1_score(y, self.train_probabilities_ >= t, zero_division=0)
                  for t in thresholds]
        self.threshold_ = float(thresholds[int(np.argmax(scores))])
        return self

    def predict_proba(self, X):
        p = self._probabilities(np.asarray(X, dtype=float), self.theta_)
        return np.column_stack((1.0 - p, p))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)

    def causal_weight_matrix(self):
        W = np.zeros((4, 4), dtype=float)
        W[0, 3], W[1, 3], W[2, 3] = self.theta_[:3]
        # No self-loops and no outgoing feedback from Churn by construction.
        return W


def main():
    X_train, X_test, y_train, y_test = prepare_data()
    model = FCMPSOClassifier().fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\nChosen training F1 threshold:", f"{model.threshold_:.4f}")
    print("\nConfusion Matrix (test):")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report (test):")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"],
                               digits=4, zero_division=0))

    fcm_metrics = (
        accuracy_score(y_test, y_pred),
        precision_score(y_test, y_pred, zero_division=0),
        recall_score(y_test, y_pred, zero_division=0),
        f1_score(y_test, y_pred, zero_division=0),
        roc_auc_score(y_test, y_prob)
    )

    rows = {name: values for name, values in BENCHMARKS.items()}
    rows["FCM (PSO)"] = fcm_metrics
    comparison = pd.DataFrame.from_dict(
        rows, orient="index",
        columns=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    )
    print("\nMODEL COMPARISON")
    print(comparison.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\nLearned causal weight matrix W (rows=source, columns=destination):")
    print(model.causal_weight_matrix())
    print("\nLearned parameters:")
    print(f"w(C1->C4) = {model.theta_[0]:.6f}")
    print(f"w(C2->C4) = {model.theta_[1]:.6f}")
    print(f"w(C3->C4) = {model.theta_[2]:.6f}")
    print(f"bias       = {model.theta_[3]:.6f}")
    print(f"slope      = {np.exp(model.theta_[4]):.6f}")
    print(f"threshold  = {model.threshold_:.6f}")
    print("\nConcept order: C1=InternetService, C2=Contract, "
          "C3=TotalCharges, C4=Churn")


if __name__ == "__main__":
    main()
