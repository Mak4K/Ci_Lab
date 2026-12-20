import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import f1_score

DATA_PATH = "../churn_data.csv"
FEATURES = ["InternetService", "Contract", "TotalCharges"]
CONCEPTS = ["InternetService", "Contract", "TotalCharges", "Churn"]
EDGE_THRESHOLD = 0.05


def prepare_data():
    df = pd.read_csv(DATA_PATH)
    df["Contract"] = df["Contract"].map(
        {"Month-to-month": 0, "One year": 1, "Two year": 2})
    df["InternetService"] = df["InternetService"].map(
        {"No": 0, "DSL": 1, "Fiber optic": 2})
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    y = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    X = df[FEATURES].copy()

    Xtr_raw, Xte_raw, ytr, yte = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)
    imputer, scaler = SimpleImputer(strategy="median"), MinMaxScaler()
    Xtr = scaler.fit_transform(imputer.fit_transform(Xtr_raw))
    Xte = scaler.transform(imputer.transform(Xte_raw))
    return (Xtr, Xte, ytr.to_numpy(), yte.to_numpy(),
            imputer, scaler, Xtr_raw)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class FCMPSOClassifier:
    def __init__(self, n_particles=40, n_iterations=80, steps=5,
                 c1=1.5, c2=1.5, random_state=42):
        self.n_particles, self.n_iterations, self.steps = n_particles, n_iterations, steps
        self.c1, self.c2 = c1, c2
        self.rng = np.random.default_rng(random_state)

    def probabilities(self, X, theta):
        w, bias, slope = theta[:3], theta[3], np.exp(theta[4])
        drive = X @ w + bias
        a = np.full(len(X), 0.5)
        for _ in range(self.steps):
            a = sigmoid(slope * (a + drive))
        return a

    def loss(self, X, y, theta):
        p = np.clip(self.probabilities(X, theta), 1e-8, 1-1e-8)
        n1, n0 = max(np.sum(y == 1), 1), max(np.sum(y == 0), 1)
        sample_w = np.where(y == 1, len(y)/(2*n1), len(y)/(2*n0))
        return float(-np.mean(sample_w * (y*np.log(p) + (1-y)*np.log(1-p))))

    def fit(self, X, y):
        lo = np.array([-1, -1, -1, -5, np.log(.1)])
        hi = np.array([1, 1, 1, 5, np.log(10.)])
        d = len(lo)
        pos = self.rng.uniform(lo, hi, (self.n_particles, d))
        vel = self.rng.uniform(-.2, .2, (self.n_particles, d))
        pb, pc = pos.copy(), np.array([self.loss(X, y, p) for p in pos])
        gi = np.argmin(pc)
        gb, gc = pb[gi].copy(), float(pc[gi])

        for it in range(self.n_iterations):
            inertia = .9 - .5 * it / max(self.n_iterations-1, 1)
            r1, r2 = self.rng.random((self.n_particles, d)), self.rng.random((self.n_particles, d))
            vel = inertia*vel + self.c1*r1*(pb-pos) + self.c2*r2*(gb-pos)
            pos = np.clip(pos + np.clip(vel, -.5, .5), lo, hi)
            costs = np.array([self.loss(X, y, p) for p in pos])
            improved = costs < pc
            pb[improved], pc[improved] = pos[improved], costs[improved]
            gi = np.argmin(pc)
            if pc[gi] < gc:
                gb, gc = pb[gi].copy(), float(pc[gi])
            if (it+1) % 10 == 0:
                print(f"PSO {it+1:02d}/{self.n_iterations} | best weighted BCE={gc:.6f}")

        self.theta_ = gb
        train_p = self.probabilities(X, gb)
        ts = np.linspace(.05, .95, 181)
        fs = [f1_score(y, train_p >= t, zero_division=0) for t in ts]
        self.threshold_ = float(ts[int(np.argmax(fs))])
        return self

    def weight_matrix(self):
        W = np.zeros((4, 4))
        W[:3, 3] = self.theta_[:3]
        return W

    def trajectory(self, x):
        w, bias, slope = self.theta_[:3], self.theta_[3], np.exp(self.theta_[4])
        drive = (np.asarray(x).reshape(1, 3) @ w + bias).item()
        a, values = .5, [.5]
        for _ in range(5):
            a = float(sigmoid(slope * (a + drive)))
            values.append(a)
        return np.array(values)


def transform_profile(internet, contract, charges, imputer, scaler):
    row = pd.DataFrame([{
        "InternetService": {"No": 0, "DSL": 1, "Fiber optic": 2}[internet],
        "Contract": {"Month-to-month": 0, "One year": 1, "Two year": 2}[contract],
        "TotalCharges": charges
    }], columns=FEATURES)
    return scaler.transform(imputer.transform(row))


def interpret_weight(feature, w):
    mag = abs(w)
    strength = ("πολύ ασθενής" if mag < .05 else
                "ασθενής" if mag < .20 else
                "μέτρια" if mag < .50 else "ισχυρή")
    if w > 0:
        effect = "θετική επίδραση: αυξάνει την ενεργοποίηση του Churn"
    elif w < 0:
        effect = "αρνητική/ανασταλτική επίδραση: μειώνει την ενεργοποίηση του Churn"
    else:
        effect = "μηδενική επίδραση στο συγκεκριμένο μοντέλο"
    print(f"- {feature} -> Churn: w={w:+.5f} ({strength}). {effect}.")


def draw_graph(ax, W):
    pos = {0: (-1, .7), 1: (-1, -.7), 2: (0, -1.2), 3: (1.15, 0)}
    fills = ["#dceeff", "#dceeff", "#dceeff", "#ffe4c7"]
    for i, (x, y) in pos.items():
        ax.scatter(x, y, s=2800, c=fills[i], edgecolors="#263238",
                   linewidths=1.5, zorder=3)
        ax.text(x, y, CONCEPTS[i], ha="center", va="center",
                fontsize=9, weight="bold", zorder=4)
    for i in range(3):
        w = W[i, 3]
        if abs(w) < EDGE_THRESHOLD:
            continue
        start, end = np.array(pos[i], float), np.array(pos[3], float)
        off = np.array([0, .07*(i-1)])
        start, end = start+off, end+off
        color = "#168a55" if w > 0 else "#c0392b"
        arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=17,
            linewidth=1.2+5*abs(w), color=color, alpha=.9,
            connectionstyle=f"arc3,rad={.10*(i-1)}",
            shrinkA=30, shrinkB=38, zorder=2)
        ax.add_patch(arrow)
        mid = (start+end)/2
        ax.text(mid[0], mid[1]+.10, f"{w:+.3f}", color=color, fontsize=9,
            weight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=.2", fc="white", ec=color))
    ax.set_title("Directed causal graph (edges: |w| ≥ 0.05)")
    ax.set_xlim(-1.7, 1.8); ax.set_ylim(-1.7, 1.5); ax.axis("off")
    ax.text(.02, .02, "Green: positive influence   Red: inhibitory influence\n"
            "Edge width ∝ |weight|", transform=ax.transAxes, fontsize=8)


def main():
    Xtr, Xte, ytr, yte, imputer, scaler, Xtr_raw = prepare_data()
    print("Training FCM + PSO...")
    model = FCMPSOClassifier().fit(Xtr, ytr)
    W = model.weight_matrix()

    print("\nFULL 4x4 CAUSAL WEIGHT MATRIX (rows=source, columns=destination)")
    print(pd.DataFrame(W, index=CONCEPTS, columns=CONCEPTS).to_string(
        float_format=lambda x: f"{x:+.5f}"))
    print(f"\nStrong-edge visualization cutoff: |w| >= {EDGE_THRESHOLD:.2f}")

    print("\n~ΜΗΝΕΙΑ ΜΑΘΗΜΕΝΩΝ ΒΑΡΩΝ")
    for feature, w in zip(FEATURES, model.theta_[:3]):
        interpret_weight(feature, float(w))
    print(f"- Bias = {model.theta_[3]:+.5f}: σταθερός όρος της διέγερσης.")
    print(f"- Slope = {np.exp(model.theta_[4]):.5f}: ελέγχει την απότομη "
          "μεταβολή της Sigmoid.")

    # Archetype charges are selected from training-set quantiles only.
    charges = pd.to_numeric(Xtr_raw["TotalCharges"], errors="coerce")
    profiles = [
        ("High-risk: Fiber + Month-to-month", "Fiber optic", "Month-to-month",
         float(charges.quantile(.75))),
        ("Medium-risk: DSL + Month-to-month", "DSL", "Month-to-month",
         float(charges.median())),
        ("Low-risk: DSL + One-year", "DSL", "One year",
         float(charges.quantile(.25)))
    ]
    trajectories = []
    print("\nWHAT-IF CUSTOMER PROFILE SIMULATIONS")
    print("Οι τιμές C4 είναι ενεργοποιήσεις/εκτιμώμενες πιθανότητες, όχι ετικέτες.")
    for name, internet, contract, total in profiles:
        x = transform_profile(internet, contract, total, imputer, scaler)
        tr = model.trajectory(x)
        trajectories.append((name, tr))
        print(f"\n{name}")
        print(f"  Raw: InternetService={internet}, Contract={contract}, TotalCharges={total:.2f}")
        print("  Scaled [C1,C2,C3]:", np.round(x[0], 4))
        for t, val in enumerate(tr):
            print(f"  t={t}: Churn activation={val:.4f}")
        print(f"  Final t=5: {tr[-1]:.4f} | class at train threshold "
              f"{model.threshold_:.4f}: "
              f"{'Churn' if tr[-1] >= model.threshold_ else 'No Churn'}")

    # Two-panel, high-resolution publication figure.
    plt.rcParams.update({"font.size": 10, "figure.dpi": 120, "savefig.dpi": 300})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                   gridspec_kw={"width_ratios": [1.05, 1.25]})
    draw_graph(ax1, W)
    for name, tr in trajectories:
        ax2.plot(range(6), tr, marker="o", linewidth=2, markersize=5, label=name)
    ax2.axhline(model.threshold_, color="black", linestyle=":",
                linewidth=1.3, label=f"Training threshold={model.threshold_:.3f}")
    ax2.set(title="Concept activation trajectories (C4 = Churn)",
            xlabel="Iteration", ylabel="Churn activation",
            xticks=range(6), ylim=(0, 1))
    ax2.grid(True, linestyle="--", alpha=.35)
    ax2.legend(fontsize=8, loc="best")
    fig.suptitle("FCM-PSO causal interpretability and what-if analysis",
                 fontsize=14, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig("fcm_causal_graph.png", bbox_inches="tight")
    plt.close(fig)
    print("\nSaved figure: fcm_causal_graph.png")

    # Qualitative comparison; actual ANFIS rules are not fabricated here.
    comparison = pd.DataFrame([
        ["Knowledge representation",
         "Αριθμητικές έννοιες και κατευθυνόμενα αιτιακά βάρη",
         "Ασαφείς συναρτήσεις συμμετοχής και κανόνες IF–THEN"],
        ["Structure",
         "Γράφος εννοιών με κατευθυνόμενες ακμές",
         "Σύνολο ασαφών κανόνων Sugeno"],
        ["Interaction modeling",
         "Συνδυαστική επίδραση εισόδων μέσω βαρών και Sigmoid",
         "Συνδυασμοί συνθηκών μέσω ταυτόχρονης ενεργοποίησης κανόνων"],
        ["Transparency",
         "Άμεση επιθεώρηση πρόσημου και μεγέθους κάθε βάρους",
         "Ερμηνεία μέσω κανόνων, βαθμών συμμετοχής και consequents"]
    ], columns=["Aspect", "FCM (PSO)", "Sugeno ANFIS"])
    print("\nFCM (PSO) vs. SUGENO ANFIS — INTERPRETABILITY")
    print(comparison.to_string(index=False))
    print("\nΣημείωση: Η σύγκριση είναι ποιοτική. Για αριθμητική ανάλυση των "
          "κανόνων ANFIS απαιτούνται οι εκπαιδευμένοι κανόνες/παράμετροι του Project 4.")
    print("Τα βάρη περιγράφουν τις επιδράσεις που έμαθε το μοντέλο και δεν "
          "αποδεικνύουν από μόνα τους πραγματική αιτιότητα.")


if __name__ == "__main__":
    main()
