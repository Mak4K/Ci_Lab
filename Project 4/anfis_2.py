
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer

# ============================================================
# 1. REPRODUCIBILITY AND CONFIGURATION
# ============================================================

RANDOM_STATE = 42
EPOCHS = 300

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

device = torch.device("cpu")

selected_features = [
    "InternetService",
    "Contract",
    "TotalCharges"
]

feature_names = selected_features

mf_labels = ["Χαμηλό", "Μεσαίο", "Υψηλό"]
english_mf_labels = ["Low", "Medium", "High"]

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

X = df[selected_features].copy()
y = df["Churn"].astype(int)

# ============================================================
# 3. TRAIN / TEST SPLIT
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
# 4. ANFIS PREPROCESSING
# Ordinal encoding + median imputation + MinMaxScaler
# ============================================================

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


X_train_encoded = encode_anfis_data(X_train)
X_test_encoded = encode_anfis_data(X_test)

# Fit imputer only on training data
imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train_encoded)
X_test_imputed = imputer.transform(X_test_encoded)

# Fit scaler only on training data
scaler = MinMaxScaler()

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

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
# 5. SUGENO ANFIS ARCHITECTURE
# 3 inputs, 3 Gaussian MFs per input, 27 rules
# ============================================================

class SugenoANFIS(nn.Module):

    def __init__(self, n_inputs=3, n_mfs=3):

        super().__init__()

        self.n_inputs = n_inputs
        self.n_mfs = n_mfs
        self.n_rules = n_mfs ** n_inputs

        # Initial Gaussian centers: 0.0, 0.5, 1.0
        initial_centers = torch.linspace(
            0.0, 1.0, n_mfs
        ).repeat(n_inputs, 1)

        self.centers = nn.Parameter(initial_centers)

        # Initial Gaussian sigma = 0.2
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

        # First-order Sugeno consequents:
        # f(x) = a1*x1 + a2*x2 + a3*x3 + b

        self.consequents = nn.Parameter(
            torch.randn(
                self.n_rules,
                n_inputs + 1
            ) * 0.05
        )

        # Generate all 27 rule combinations
        combinations = torch.cartesian_prod(
            *[torch.arange(n_mfs) for _ in range(n_inputs)]
        )

        self.register_buffer(
            "rule_indices",
            combinations
        )

    def get_sigmas(self):

        return (
            torch.nn.functional.softplus(
                self.raw_sigmas
            ) + 1e-3
        )

    def get_memberships(self, x):

        sigmas = self.get_sigmas()

        differences = (
            x.unsqueeze(2)
            - self.centers.unsqueeze(0)
        )

        memberships = torch.exp(
            -0.5 * (
                differences / sigmas.unsqueeze(0)
            ) ** 2
        )

        return memberships

    def get_rule_details(self, x):

        batch_size = x.shape[0]

        memberships = self.get_memberships(x)

        # Get the selected MF for each input of every rule
        selected_memberships = torch.stack([
            memberships[:, i, self.rule_indices[:, i]]
            for i in range(self.n_inputs)
        ], dim=2)

        # Product of memberships using log space
        log_firing = torch.log(
            selected_memberships.clamp_min(1e-12)
        ).sum(dim=2)

        # Normalized firing strengths
        firing_strengths = torch.softmax(
            log_firing,
            dim=1
        )

        # First-order Sugeno rule outputs
        x_extended = torch.cat([
            x,
            torch.ones(
                batch_size, 1,
                device=x.device
            )
        ], dim=1)

        rule_outputs = (
            x_extended @ self.consequents.T
        )

        return firing_strengths, rule_outputs

    def forward(self, x):

        firing_strengths, rule_outputs = (
            self.get_rule_details(x)
        )

        output = (
            firing_strengths * rule_outputs
        ).sum(dim=1, keepdim=True)

        # Return logits
        return output


# ============================================================
# 6. INITIALIZE ANFIS AND SAVE INITIAL MF PARAMETERS
# ============================================================

anfis = SugenoANFIS(
    n_inputs=3,
    n_mfs=3
).to(device)

# Save initial centers and widths BEFORE training
with torch.no_grad():

    initial_centers = (
        anfis.centers.detach().cpu().numpy().copy()
    )

    initial_sigmas = (
        anfis.get_sigmas().detach().cpu().numpy().copy()
    )

print("\nInitial Membership Function Parameters:")
print("Centers:\n", initial_centers)
print("Sigmas:\n", initial_sigmas)

# ============================================================
# 7. TRAIN ANFIS
# Same training setup: 300 epochs, Adam, BCEWithLogitsLoss
# ============================================================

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

print("\n" + "=" * 60)
print("TRAINING SUGENO ANFIS")
print("=" * 60)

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
# 8. EXTRACT LEARNED MEMBERSHIP FUNCTION PARAMETERS
# ============================================================

anfis.eval()

with torch.no_grad():

    learned_centers = (
        anfis.centers.detach().cpu().numpy().copy()
    )

    learned_sigmas = (
        anfis.get_sigmas().detach().cpu().numpy().copy()
    )

print("\nLearned Membership Function Parameters:")

for i, feature in enumerate(feature_names):

    print(f"\n{feature}:")

    for j in range(3):

        print(
            f"{english_mf_labels[j]}: "
            f"Center = {learned_centers[i, j]:.4f}, "
            f"Sigma = {learned_sigmas[i, j]:.4f}"
        )

# ============================================================
# 9. PLOT MEMBERSHIP FUNCTIONS BEFORE AND AFTER TRAINING
# 3 rows x 2 columns
# ============================================================

def gaussian_membership(x, center, sigma):

    return np.exp(
        -0.5 * ((x - center) / sigma) ** 2
    )


x_plot = np.linspace(-0.5, 1.5, 500)

fig, axes = plt.subplots(
    nrows=3,
    ncols=2,
    figsize=(15, 13),
    sharex=True
)

fig.suptitle(
    "Sugeno ANFIS - Membership Functions Before and After Training",
    fontsize=16,
    fontweight="bold"
)

for i, feature in enumerate(feature_names):

    # Left column: initial MFs
    ax_before = axes[i, 0]

    for j in range(3):

        y_plot = gaussian_membership(
            x_plot,
            initial_centers[i, j],
            initial_sigmas[i, j]
        )

        ax_before.plot(
            x_plot,
            y_plot,
            linewidth=2,
            label=english_mf_labels[j]
        )

    ax_before.set_title(
        f"{feature} - Before Training",
        fontsize=12
    )

    ax_before.set_ylabel("Membership Degree")
    ax_before.set_xlabel("Scaled Input Value")
    ax_before.set_ylim(-0.05, 1.05)
    ax_before.set_xlim(-0.5, 1.5)
    ax_before.grid(True, linestyle="--", alpha=0.5)
    ax_before.legend()

    # Right column: learned MFs
    ax_after = axes[i, 1]

    for j in range(3):

        y_plot = gaussian_membership(
            x_plot,
            learned_centers[i, j],
            learned_sigmas[i, j]
        )

        ax_after.plot(
            x_plot,
            y_plot,
            linewidth=2,
            label=english_mf_labels[j]
        )

    ax_after.set_title(
        f"{feature} - After Training",
        fontsize=12
    )

    ax_after.set_ylabel("Membership Degree")
    ax_after.set_xlabel("Scaled Input Value")
    ax_after.set_ylim(-0.05, 1.05)
    ax_after.set_xlim(-0.5, 1.5)
    ax_after.grid(True, linestyle="--", alpha=0.5)
    ax_after.legend()

plt.tight_layout(rect=[0, 0, 1, 0.96])

plt.savefig(
    "anfis_mfs_before_after.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nMembership function plot saved as:")
print("anfis_mfs_before_after.png")

plt.show()

# ============================================================
# 10. CALCULATE RULE FIRING STRENGTHS
# Across BOTH training and test datasets
# ============================================================

X_all_scaled = np.vstack([
    X_train_scaled,
    X_test_scaled
])

X_all_tensor = torch.tensor(
    X_all_scaled,
    dtype=torch.float32,
    device=device
)

with torch.no_grad():

    all_firing_strengths, all_rule_outputs = (
        anfis.get_rule_details(X_all_tensor)
    )

    firing_array = (
        all_firing_strengths.cpu().numpy()
    )

    consequent_array = (
        all_rule_outputs.cpu().numpy()
    )

# Mean normalized firing strength of every rule
mean_firing_weights = firing_array.mean(axis=0)

# ============================================================
# 11. CALCULATE REPRESENTATIVE RULE CONSEQUENTS
# ============================================================

# For each rule:
# Calculate the firing-strength-weighted mean consequent.
#
# This gives a representative rule output across the dataset.
# Apply sigmoid to obtain its representative churn probability.

rule_consequents = []

rule_probabilities = []

for rule_index in range(anfis.n_rules):

    weights = firing_array[:, rule_index]
    outputs = consequent_array[:, rule_index]

    representative_consequent = np.average(
        outputs,
        weights=weights
    )

    representative_probability = (
        1 / (1 + np.exp(-np.clip(
            representative_consequent, -500, 500
        )))
    )

    rule_consequents.append(
        representative_consequent
    )

    rule_probabilities.append(
        representative_probability
    )

rule_consequents = np.array(rule_consequents)
rule_probabilities = np.array(rule_probabilities)

# ============================================================
# 12. DOMAIN MEANINGS FOR LINGUISTIC VARIABLES
# ============================================================

domain_meanings = {
    "InternetService": {
        0: "No",
        1: "DSL",
        2: "Fiber optic"
    },

    "Contract": {
        0: "Month-to-month",
        1: "One year",
        2: "Two year"
    },

    "TotalCharges": {
        0: "Σχετικά χαμηλές συνολικές χρεώσεις",
        1: "Σχετικά μεσαίες συνολικές χρεώσεις",
        2: "Σχετικά υψηλές συνολικές χρεώσεις"
    }
}

# ============================================================
# 13. RANK ALL 27 RULES AND EXTRACT TOP 5
# ============================================================

rule_indices = (
    anfis.rule_indices.cpu().numpy()
)

rules = []

for i in range(anfis.n_rules):

    mf_indices = rule_indices[i]

    internet_mf = int(mf_indices[0])
    contract_mf = int(mf_indices[1])
    charges_mf = int(mf_indices[2])

    probability = rule_probabilities[i]

    churn_label = (
        "Υψηλή (Churn)"
        if probability >= 0.5
        else "Χαμηλή (No Churn)"
    )

    rules.append({
        "Rule": i + 1,
        "Mean Firing Weight": mean_firing_weights[i],
        "InternetService": mf_labels[internet_mf],
        "InternetService Meaning": domain_meanings[
            "InternetService"
        ][internet_mf],
        "Contract": mf_labels[contract_mf],
        "Contract Meaning": domain_meanings[
            "Contract"
        ][contract_mf],
        "TotalCharges": mf_labels[charges_mf],
        "TotalCharges Meaning": domain_meanings[
            "TotalCharges"
        ][charges_mf],
        "Sugeno Consequent": rule_consequents[i],
        "P(Churn)": probability,
        "Churn Classification": churn_label
    })

rules_df = pd.DataFrame(rules)

# Rank by mean normalized firing strength
rules_df = rules_df.sort_values(
    by="Mean Firing Weight",
    ascending=False
).reset_index(drop=True)

top_5_rules = rules_df.head(5).copy()

# ============================================================
# 14. PRINT TOP-5 FUZZY RULE SUMMARY TABLE
# ============================================================

print("\n" + "=" * 110)
print("TOP 5 FUZZY RULES - SUGENO ANFIS")
print("=" * 110)

display_columns = [
    "Rule",
    "Mean Firing Weight",
    "InternetService",
    "InternetService Meaning",
    "Contract",
    "Contract Meaning",
    "TotalCharges",
    "TotalCharges Meaning",
    "Sugeno Consequent",
    "P(Churn)",
    "Churn Classification"
]

print(
    top_5_rules[display_columns].round(4).to_string(index=False)
)

# ============================================================
# 15. PRINT TOP-5 RULES IN GREEK LINGUISTIC FORM
# ============================================================

print("\n" + "=" * 110)
print("ΛΕΚΤΙΚΗ ΕΡΜΗΝΕΙΑ ΤΩΝ 5 ΙΣΧΥΡΟΤΕΡΩΝ ΑΣΑΦΩΝ ΚΑΝΟΝΩΝ")
print("=" * 110)

for rank, (_, rule) in enumerate(
    top_5_rules.iterrows(),
    start=1
):

    probability = rule["P(Churn)"]

    churn_label = rule["Churn Classification"]

    print(
        f"\nΚανόνας #{rank} "
        f"(Μέσο Βάρος Ενεργοποίησης: "
        f"{rule['Mean Firing Weight']:.4f}):"
    )

    print(
        f"ΑΝ το InternetService είναι "
        f"{rule['InternetService']} "
        f"({rule['InternetService Meaning']}) "
        f"ΚΑΙ το Contract είναι "
        f"{rule['Contract']} "
        f"({rule['Contract Meaning']}) "
        f"ΚΑΙ το TotalCharges είναι "
        f"{rule['TotalCharges']} "
        f"({rule['TotalCharges Meaning']}) "
        f"ΤΟΤΕ η τάση αποχώρησης (Churn) είναι "
        f"{churn_label} "
        f"(Έξοδος Sugeno = "
        f"{rule['Sugeno Consequent']:.4f}, "
        f"P(Churn) = {probability:.4f})."
    )

# ============================================================
# 16. SAVE RULE TABLE
# ============================================================

rules_df.to_csv(
    "anfis_all_27_rules.csv",
    index=False,
    encoding="utf-8-sig"
)

top_5_rules.to_csv(
    "anfis_top_5_rules.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("INTERPRETABILITY OUTPUTS SAVED")
print("=" * 60)

print("1. anfis_mfs_before_after.png")
print("2. anfis_all_27_rules.csv")
print("3. anfis_top_5_rules.csv")
