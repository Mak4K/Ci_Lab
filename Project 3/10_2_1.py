import pandas as pd
import numpy as np
import random

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix
)

# 1. LOAD AND PREPARE DATASET
df = pd.read_csv("../churn_data.csv")
df = df.drop(columns=["customerID"], errors="ignore")

if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

target = "Churn"
y = df[target].astype(str).str.strip()

if set(y.dropna().unique()) <= {"Yes", "No"}:
    y = y.map({"Yes": 1, "No": 0})
else:
    raise ValueError("Expected Churn target values: Yes/No")

df = df.drop(columns=[target])
valid = y.notna()
X = df.loc[valid].copy()
y = y.loc[valid].astype(int)

# 2. OUTER TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. INTERNAL SPLIT FOR GENETIC ALGORITHM
X_ga_train, X_ga_val, y_ga_train, y_ga_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

feature_names = X_train.columns.tolist()
n_features = len(feature_names)

if n_features < 3:
    raise ValueError("At least 3 features are required.")

# 4. PREPROCESSING FUNCTION
def create_preprocessor(features):
    numeric = [
        col for col in features
        if pd.api.types.is_numeric_dtype(X_train[col])
    ]
    categorical = [col for col in features if col not in numeric]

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

# 5. MLP FITNESS FUNCTION
fitness_cache = {}

def fitness(chromosome):
    key = tuple(chromosome)
    if key in fitness_cache:
        return fitness_cache[key]

    selected = [
        feature_names[i]
        for i in range(n_features)
        if chromosome[i] == 1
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
        class_weight="balanced", y=y_ga_train
    )

    model.fit(
        X_ga_train[selected], y_ga_train,
        classifier__sample_weight=weights
    )

    predictions = model.predict(X_ga_val[selected])
    score = f1_score(y_ga_val, predictions, zero_division=0)
    fitness_cache[key] = score
    return score

# 6. GENETIC ALGORITHM
POPULATION_SIZE = 20
GENERATIONS = 15
MUTATION_RATE = 0.20
ELITISM = 1

random.seed(42)
np.random.seed(42)

def create_chromosome():
    chromosome = [0] * n_features
    selected = random.sample(range(n_features), 3)
    for i in selected:
        chromosome[i] = 1
    return chromosome

def repair(chromosome):
    selected = [i for i, gene in enumerate(chromosome) if gene == 1]

    if len(selected) > 3:
        remove = random.sample(selected, len(selected) - 3)
        for i in remove:
            chromosome[i] = 0
    elif len(selected) < 3:
        available = [i for i, gene in enumerate(chromosome) if gene == 0]
        add = random.sample(available, 3 - len(selected))
        for i in add:
            chromosome[i] = 1

    return chromosome

def tournament_selection(population, scores):
    candidates = random.sample(range(len(population)), 3)
    winner = max(candidates, key=lambda i: scores[i])
    return population[winner].copy()

def crossover(parent1, parent2):
    child = [
        parent1[i] if random.random() < 0.5 else parent2[i]
        for i in range(n_features)
    ]
    return repair(child)

def mutate(chromosome):
    if random.random() < MUTATION_RATE:
        selected = [i for i, gene in enumerate(chromosome) if gene == 1]
        unselected = [i for i, gene in enumerate(chromosome) if gene == 0]

        remove = random.choice(selected)
        add = random.choice(unselected)
        chromosome[remove] = 0
        chromosome[add] = 1

    return chromosome

population = [create_chromosome() for _ in range(POPULATION_SIZE)]
best_chromosome = None
best_score = -1

for generation in range(GENERATIONS):
    scores = [fitness(chromosome) for chromosome in population]

    generation_best = np.argmax(scores)
    current_score = scores[generation_best]

    if current_score > best_score:
        best_score = current_score
        best_chromosome = population[generation_best].copy()

    current_features = [
        feature_names[i]
        for i in range(n_features)
        if population[generation_best][i] == 1
    ]

    print(
        f"Generation {generation + 1}/{GENERATIONS} | "
        f"Best F1: {current_score:.4f} | "
        f"Features: {current_features}"
    )

    elite = population[generation_best].copy()
    new_population = [elite]

    while len(new_population) < POPULATION_SIZE:
        parent1 = tournament_selection(population, scores)
        parent2 = tournament_selection(population, scores)
        child = crossover(parent1, parent2)
        child = mutate(child)
        new_population.append(child)

    population = new_population

# 7. DISPLAY BEST FEATURES
selected_features = [
    feature_names[i]
    for i in range(n_features)
    if best_chromosome[i] == 1
]

print("\n=== Genetic Algorithm Results ===")
print("\nSelected features:", selected_features)
print(f"Best validation F1: {best_score:.3f}")

# 8. TRAIN FINAL MLP WITH SELECTED FEATURES
final_model = Pipeline([
    ("preprocessor", create_preprocessor(selected_features)),
    ("classifier", MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=500,
        random_state=42,
        early_stopping=False
    ))
])

final_weights = compute_sample_weight(
    class_weight="balanced", y=y_train
)

final_model.fit(
    X_train[selected_features], y_train,
    classifier__sample_weight=final_weights
)

# 9. GET TRANSFORMED FEATURE NAMES
transformed_features = final_model.named_steps[
    "preprocessor"
].get_feature_names_out()

print("\n=== Selected Original Features ===")
print(transformed_features)

# 10. FINAL TEST EVALUATION
pred = final_model.predict(X_test[selected_features])
prob = final_model.predict_proba(X_test[selected_features])[:, 1]

print("\n=== Final Test Results ===")
print(classification_report(
    y_test, pred,
    target_names=["No", "Yes"],
    digits=4,
    zero_division=0
))

print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
print(f"\nAccuracy: {accuracy_score(y_test, pred):.4f}")
print(f"Precision: {precision_score(y_test, pred, zero_division=0):.4f}")
print(f"Recall: {recall_score(y_test, pred, zero_division=0):.4f}")
print(f"F1-score: {f1_score(y_test, pred, zero_division=0):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, prob):.4f}")
