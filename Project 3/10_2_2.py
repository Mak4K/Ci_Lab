import pandas as pd
import numpy as np
import random

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

# 1. LOAD AND PREPARE DATASET

df = pd.read_csv("../churn_data.csv")
df = df.drop(columns=["customerID"], errors="ignore")

if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

df["Churn"] = (
    df["Churn"].astype(str).str.strip().map({"Yes": 1, "No": 0})
)
df = df.dropna(subset=["Churn"])

X = df.drop(columns=["Churn"])
y = df["Churn"].astype(int)

# One common outer split for every experiment
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Identify original numerical and categorical features
numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

# 2. PREPROCESSING FUNCTION

def create_preprocessor(features):
    numeric = [
        col for col in features
        if col in numeric_features
    ]
    categorical = [
        col for col in features
        if col in categorical_features
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, categorical)
    ])

# 3. CLASSIFIERS
# Same hyperparameters in every experiment

def create_models():
    return {
        "MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=500,
            random_state=42,
            early_stopping=False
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

# 4. TRAIN AND EVALUATE ALL THREE MODELS

def evaluate_models(features, scenario):
    results = []
    fitted_models = {}

    for name, classifier in create_models().items():
        pipeline = Pipeline([
            ("preprocessor", create_preprocessor(features)),
            ("classifier", classifier)
        ])

        # Balanced sample weights for MLP
        if name == "MLP":
            weights = compute_sample_weight(
                class_weight="balanced",
                y=y_train
            )
            pipeline.fit(
                X_train[features],
                y_train,
                classifier__sample_weight=weights
            )
        else:
            pipeline.fit(X_train[features], y_train)

        predictions = pipeline.predict(X_test[features])
        probabilities = pipeline.predict_proba(X_test[features])[:, 1]

        results.append({
            "Scenario": scenario,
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

        fitted_models[name] = pipeline

    return pd.DataFrame(results), fitted_models

# 5. SCENARIO 1: FULL-FEATURE BASELINE

all_features = X_train.columns.tolist()

baseline_results, baseline_models = evaluate_models(
    all_features,
    "All Features"
)

# 6. SCENARIO 2: RANDOM FOREST FEATURE SELECTION
# Aggregate one-hot importance back to original features

rf_pipeline = baseline_models["Random Forest"]

fitted_preprocessor = rf_pipeline.named_steps["preprocessor"]
rf_classifier = rf_pipeline.named_steps["classifier"]

importances = rf_classifier.feature_importances_
importance_by_feature = {}

# Numerical features: each original feature produces one column
numeric_slice = fitted_preprocessor.output_indices_["num"]
numeric_importances = importances[numeric_slice]

for feature, importance in zip(numeric_features, numeric_importances):
    importance_by_feature[feature] = importance

# Categorical features: sum the importances of their one-hot columns
categorical_slice = fitted_preprocessor.output_indices_["cat"]
categorical_importances = importances[categorical_slice]

encoder = fitted_preprocessor.named_transformers_[
    "cat"
].named_steps["encoder"]

position = 0

for feature, categories in zip(
    categorical_features,
    encoder.categories_
):
    number_of_columns = len(categories)

    importance = categorical_importances[
        position:position + number_of_columns
    ].sum()

    importance_by_feature[feature] = importance
    position += number_of_columns

# Rank original features and keep the top three
rf_importance_table = pd.DataFrame({
    "Feature": list(importance_by_feature.keys()),
    "Importance": list(importance_by_feature.values())
}).sort_values("Importance", ascending=False)

rf_selected_features = (
    rf_importance_table.head(3)["Feature"].tolist()
)

print("\n" + "=" * 65)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 65)
print(rf_importance_table.to_string(index=False))
print("\nSelected RF features:", rf_selected_features)

rf_selection_results, rf_selection_models = evaluate_models(
    rf_selected_features,
    "RF Top 3 Features"
)

# 7. SCENARIO 3: GENETIC ALGORITHM FEATURE SELECTION
# Fitness = MLP validation F1-score
# Uses only an internal split of the outer training set

X_ga_train, X_ga_val, y_ga_train, y_ga_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

feature_names = X_train.columns.tolist()
n_features = len(feature_names)

POPULATION_SIZE = 20
GENERATIONS = 15
MUTATION_RATE = 0.20

random.seed(42)
np.random.seed(42)

fitness_cache = {}

def fitness(chromosome):
    key = tuple(chromosome)

    if key in fitness_cache:
        return fitness_cache[key]

    selected = [
        feature_names[i]
        for i, gene in enumerate(chromosome)
        if gene == 1
    ]

    model = Pipeline([
        ("preprocessor", create_preprocessor(selected)),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=500,
            random_state=42,
            early_stopping=False
        ))
    ])

    weights = compute_sample_weight(
        class_weight="balanced",
        y=y_ga_train
    )

    model.fit(
        X_ga_train[selected],
        y_ga_train,
        classifier__sample_weight=weights
    )

    predictions = model.predict(X_ga_val[selected])

    score = f1_score(
        y_ga_val,
        predictions,
        zero_division=0
    )

    fitness_cache[key] = score
    return score

# Create a chromosome with exactly three selected features
def create_chromosome():
    chromosome = [0] * n_features

    for i in random.sample(range(n_features), 3):
        chromosome[i] = 1

    return chromosome

# Ensure that every chromosome has exactly three selected features
def repair(chromosome):
    selected = [
        i for i, gene in enumerate(chromosome)
        if gene == 1
    ]

    if len(selected) > 3:
        for i in random.sample(selected, len(selected) - 3):
            chromosome[i] = 0

    elif len(selected) < 3:
        available = [
            i for i, gene in enumerate(chromosome)
            if gene == 0
        ]

        for i in random.sample(available, 3 - len(selected)):
            chromosome[i] = 1

    return chromosome

# Tournament selection
def tournament_selection(population, scores):
    candidates = random.sample(range(len(population)), 3)
    winner = max(candidates, key=lambda i: scores[i])
    return population[winner].copy()

# Uniform crossover
def crossover(parent1, parent2):
    child = [
        parent1[i] if random.random() < 0.5 else parent2[i]
        for i in range(n_features)
    ]

    return repair(child)

# Swap mutation
def mutate(chromosome):
    if random.random() < MUTATION_RATE:
        selected = [
            i for i, gene in enumerate(chromosome)
            if gene == 1
        ]

        unselected = [
            i for i, gene in enumerate(chromosome)
            if gene == 0
        ]

        remove = random.choice(selected)
        add = random.choice(unselected)

        chromosome[remove] = 0
        chromosome[add] = 1

    return chromosome

# Initialize population
population = [
    create_chromosome()
    for _ in range(POPULATION_SIZE)
]

best_chromosome = None
best_score = -1

# Run the GA
for generation in range(GENERATIONS):
    scores = [fitness(chromosome) for chromosome in population]

    generation_best = int(np.argmax(scores))
    current_score = scores[generation_best]

    if current_score > best_score:
        best_score = current_score
        best_chromosome = population[generation_best].copy()

    current_features = [
        feature_names[i]
        for i, gene in enumerate(population[generation_best])
        if gene == 1
    ]

    print(
        f"Generation {generation + 1}/{GENERATIONS} | "
        f"Best F1: {current_score:.4f} | "
        f"Features: {current_features}"
    )

    # Preserve the best individual (elitism)
    new_population = [
        population[generation_best].copy()
    ]

    while len(new_population) < POPULATION_SIZE:
        parent1 = tournament_selection(population, scores)
        parent2 = tournament_selection(population, scores)

        child = crossover(parent1, parent2)
        child = mutate(child)

        new_population.append(child)

    population = new_population

ga_selected_features = [
    feature_names[i]
    for i, gene in enumerate(best_chromosome)
    if gene == 1
]

print("\n" + "=" * 65)
print("GENETIC ALGORITHM RESULTS")
print("=" * 65)
print("Selected GA features:", ga_selected_features)
print(f"Best validation F1: {best_score:.4f}")

ga_results, ga_models = evaluate_models(
    ga_selected_features,
    "GA Top 3 Features"
)

# 8. COMBINE ALL RESULTS

all_results = pd.concat(
    [baseline_results, rf_selection_results, ga_results],
    ignore_index=True
)

print("\n" + "=" * 75)
print("SCENARIO 1: FULL-FEATURE BASELINE")
print("=" * 75)
print(
    baseline_results.drop(columns="Scenario")
    .round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("SCENARIO 2: RANDOM FOREST TOP 3 FEATURES")
print("=" * 75)
print("Features:", rf_selected_features)
print(
    rf_selection_results.drop(columns="Scenario")
    .round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("SCENARIO 3: GENETIC ALGORITHM TOP 3 FEATURES")
print("=" * 75)
print("Features:", ga_selected_features)
print(
    ga_results.drop(columns="Scenario")
    .round(4).to_string(index=False)
)

# 9. SIDE-BY-SIDE COMPARISON

print("\n" + "=" * 90)
print("FINAL COMPARISON: ALL SCENARIOS")
print("=" * 90)

print(
    all_results.round(4).to_string(index=False)
)

# Compare feature selection methods for each model
print("\n" + "=" * 75)
print("BEST FEATURE SELECTION METHOD PER MODEL (BY F1)")
print("=" * 75)

selection_results = pd.concat(
    [rf_selection_results, ga_results],
    ignore_index=True
)

for model_name in ["MLP", "SVM", "Random Forest"]:
    model_results = selection_results[
        selection_results["Model"] == model_name
    ]
    best_row = model_results.loc[
        model_results["F1-score"].idxmax()
    ]
    print(
        f"{model_name}: {best_row['Scenario']} "
        f"(F1 = {best_row['F1-score']:.4f})"
    )
