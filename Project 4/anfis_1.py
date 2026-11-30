import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix
)

# ============================================================
# 1. REPRODUCIBILITY AND DEVICE
# ============================================================

RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

device = torch.device("cpu")

# ============================================================
# 2. LOAD AND PREPARE DATASET
# ============================================================

df = pd.read_csv("../churn_data.csv")

df = df.drop(columns=["customerID"], errors="ignore")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df["Churn"] = (
    df["Churn"].astype(str).str.strip()
    .map({"Yes": 1, "No": 0})
)

df = df.dropna(subset=["Churn"])

X = df.drop(columns=["Churn"])
y = df["Churn"].astype(int)

# Use the three GA-selected original features
selected_features = [
    "InternetService",
    "Contract",
    "TotalCharges"
]

X = X[selected_features].copy()

# ============================================================
# 3. COMMON TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ============================================================
# 4. CLASSIC MODEL PREPROCESSING
# MLP, SVM and Random Forest
# ============================================================

numeric_features = ["TotalCharges"]

categorical_features = [
    "InternetService",
    "Contract"
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


def create_classic_preprocessor():
    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])


# ============================================================
# 5. DEFINE CLASSIC MODELS
# Same hyperparameters as the previous baseline
# ============================================================

def create_models():
    return {
        "MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=500,
            random_state=42,
            early_stopping=True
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


# ============================================================
# 6. TRAIN AND EVALUATE CLASSIC MODELS
# ============================================================

results = []
trained_models = {}

for name, classifier in create_models().items():

    pipeline = Pipeline([
        ("preprocessor", create_classic_preprocessor()),
        ("classifier", classifier)
    ])

    if name == "MLP":
        # Balanced sample weights for MLP
        mlp_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )

        pipeline.fit(
            X_train,
            y_train,
            classifier__sample_weight=mlp_weights
        )
    else:
        pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    trained_models[name] = pipeline

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    })

    print("\n" + "=" * 55)
    print(name, "- CONFUSION MATRIX")
    print("=" * 55)
    print(confusion_matrix(y_test, predictions))

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["No Churn", "Churn"],
        digits=4,
        zero_division=0
    ))

# ============================================================
# 7. ANFIS DATA PREPROCESSING
# Ordinal encoding + median imputation + MinMax scaling
# ============================================================

# Domain-based ordinal mappings
internet_mapping = {
    "No": 0,
    "DSL": 1,
    "Fiber optic": 2
}

contract_mapping = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
}


def encode_anfis_data(data):
    encoded = pd.DataFrame(index=data.index)

    encoded["InternetService"] = (
        data["InternetService"].map(internet_mapping)
    )

    encoded["Contract"] = (
        data["Contract"].map(contract_mapping)
    )

    encoded["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )

    return encoded


X_train_anfis = encode_anfis_data(X_train)
X_test_anfis = encode_anfis_data(X_test)

# Fit imputer ONLY on training data
anfis_imputer = SimpleImputer(strategy="median")

X_train_imputed = anfis_imputer.fit_transform(
    X_train_anfis
)

X_test_imputed = anfis_imputer.transform(
    X_test_anfis
)

# Fit scaler ONLY on training data
anfis_scaler = MinMaxScaler()

X_train_scaled = anfis_scaler.fit_transform(
    X_train_imputed
)

X_test_scaled = anfis_scaler.transform(
    X_test_imputed
)

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(
    X_train_scaled,
    dtype=torch.float32,
    device=device
)

X_test_tensor = torch.tensor(
    X_test_scaled,
    dtype=torch.float32,
    device=device
)

y_train_tensor = torch.tensor(
    y_train.to_numpy().reshape(-1, 1),
    dtype=torch.float32,
    device=device
)


# ============================================================
# 8. SUGENO ANFIS MODEL
# Three inputs, three Gaussian MFs per input
# 3^3 = 27 rules
# ============================================================

class SugenoANFIS(nn.Module):

    def __init__(self, n_inputs=3, n_mfs=3):
        super().__init__()

        self.n_inputs = n_inputs
        self.n_mfs = n_mfs
        self.n_rules = n_mfs ** n_inputs

        # Gaussian membership centers: 0.0, 0.5, 1.0
        initial_centers = torch.linspace(
            0.0, 1.0, n_mfs
        ).repeat(n_inputs, 1)

        self.centers = nn.Parameter(initial_centers)

        # Initialize Gaussian standard deviations
        initial_sigma = 0.2

        raw_sigma = np.log(
            np.exp(initial_sigma) - 1
        )

        self.raw_sigmas = nn.Parameter(
            torch.full(
                (n_inputs, n_mfs),
                float(raw_sigma)
            )
        )

        # Every rule has a first-order linear consequent:
        # f(x) = a1*x1 + a2*x2 + a3*x3 + b
        self.consequents = nn.Parameter(
            torch.randn(
                self.n_rules,
                n_inputs + 1
            ) * 0.05
        )

        # Rule combinations
        combinations = torch.cartesian_prod(
            *[torch.arange(n_mfs) for _ in range(n_inputs)]
        )

        self.register_buffer(
            "rule_indices",
            combinations
        )

    def forward(self, x):
        batch_size = x.shape[0]

        # Positive Gaussian widths
        sigmas = torch.nn.functional.softplus(
            self.raw_sigmas
        ) + 1e-3

        # Gaussian membership values
        # Shape: batch x inputs x membership functions
        differences = (
                x.unsqueeze(2)
                - self.centers.unsqueeze(0)
        )

        memberships = torch.exp(
            -0.5 * (differences / sigmas.unsqueeze(0)) ** 2
        )

        # Calculate rule firing strengths
        # Each rule selects one MF from each input
        selected_memberships = torch.stack([
            memberships[:, i, self.rule_indices[:, i]]
            for i in range(self.n_inputs)
        ], dim=2)

        # Product of memberships using log space
        log_firing = torch.log(
            selected_memberships.clamp_min(1e-12)
        ).sum(dim=2)

        # Normalize firing strengths
        firing_strengths = torch.softmax(
            log_firing,
            dim=1
        )

        # First-order Sugeno consequents
        x_extended = torch.cat([
            x,
            torch.ones(batch_size, 1, device=x.device)
        ], dim=1)

        rule_outputs = (
                x_extended @ self.consequents.T
        )

        # Weighted sum of rule outputs
        output = (
                firing_strengths * rule_outputs
        ).sum(dim=1, keepdim=True)

        # Return logits (no sigmoid here)
        return output


# ============================================================
# 9. TRAIN ANFIS WITH IMBALANCE-AWARE LOSS
# ============================================================

anfis = SugenoANFIS(
    n_inputs=3,
    n_mfs=3
).to(device)

# Positive class weight = negatives / positives
positive_count = (y_train == 1).sum()
negative_count = (y_train == 0).sum()

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32,
    device=device
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.Adam(
    anfis.parameters(),
    lr=0.01
)

EPOCHS = 300

print("\n" + "=" * 55)
print("TRAINING SUGENO ANFIS")
print("=" * 55)

print("Number of rules:", anfis.n_rules)
print("Positive class weight:", round(pos_weight.item(), 4))

for epoch in range(EPOCHS):

    anfis.train()

    optimizer.zero_grad()

    logits = anfis(X_train_tensor)

    loss = criterion(
        logits,
        y_train_tensor
    )

    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {loss.item():.4f}"
        )

# ============================================================
# 10. ANFIS TEST EVALUATION
# ============================================================

anfis.eval()

with torch.no_grad():
    test_logits = anfis(X_test_tensor)

    probabilities = torch.sigmoid(
        test_logits
    ).cpu().numpy().ravel()

predictions = (probabilities >= 0.5).astype(int)

results.append({
    "Model": "Sugeno ANFIS",
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(
        y_test, predictions, zero_division=0
    ),
    "Recall": recall_score(
        y_test, predictions, zero_division=0
    ),
    "F1-score": f1_score(
        y_test, predictions, zero_division=0
    ),
    "ROC-AUC": roc_auc_score(y_test, probabilities)
})

trained_models["Sugeno ANFIS"] = anfis

print("\n" + "=" * 55)
print("SUGENO ANFIS - CONFUSION MATRIX")
print("=" * 55)
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["No Churn", "Churn"],
    digits=4,
    zero_division=0
))

# ============================================================
# 11. FINAL MODEL COMPARISON
# ============================================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 75)
print("FINAL MODEL COMPARISON")
print("=" * 75)

print(
    comparison.round(4).to_string(index=False)
)

# ============================================================
# 12. DISPLAY ANFIS MEMBERSHIP FUNCTION PARAMETERS
# ============================================================

print("\n" + "=" * 55)
print("LEARNED ANFIS MEMBERSHIP FUNCTIONS")
print("=" * 55)

with torch.no_grad():
    learned_centers = anfis.centers.cpu().numpy()

    learned_sigmas = (
            torch.nn.functional.softplus(
                anfis.raw_sigmas
            ) + 1e-3
    ).cpu().numpy()

for i, feature in enumerate(selected_features):

    print(f"\n{feature}:")

    for j in range(3):
        print(
            f"MF {j + 1}: "
            f"Center = {learned_centers[i, j]:.4f}, "
            f"Sigma = {learned_sigmas[i, j]:.4f}"
        )
