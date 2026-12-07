
from pathlib import Path
import sys
import json
import warnings

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from features import engineer_features, INPUT_COLUMNS

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "latency_breach"

# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

v1 = pd.read_csv(RAW_DIR / "network_v1.csv")
v2 = pd.read_csv(RAW_DIR / "network_v2.csv")

print("V1 dataset shape:", v1.shape)
print("V2 dataset shape:", v2.shape)

# --------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

def split_dataset(data):
    X = data[INPUT_COLUMNS].copy()
    y = data[TARGET].astype(int)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=21,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=21,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


v1_train = split_dataset(v1)
v2_train = split_dataset(v2)

X_train = pd.concat(
    [v1_train[0], v2_train[0]],
    ignore_index=True
)
y_train = pd.concat(
    [v1_train[3], v2_train[3]],
    ignore_index=True
)

X_val = pd.concat(
    [v1_train[1], v2_train[1]],
    ignore_index=True
)
y_val = pd.concat(
    [v1_train[4], v2_train[4]],
    ignore_index=True
)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))

# Save feature-store input versions
X_train.assign(latency_breach=y_train.values).to_csv(
    PROCESSED_DIR / "training_features.csv",
    index=False
)
X_val.assign(latency_breach=y_val.values).to_csv(
    PROCESSED_DIR / "validation_features.csv",
    index=False
)

# --------------------------------------------------
# 4. BUILD MACHINE LEARNING PIPELINE
# --------------------------------------------------

def make_pipeline(model):
    return Pipeline([
        (
            "feature_engineering",
            FunctionTransformer(
                engineer_features,
                validate=False
            )
        ),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])


# --------------------------------------------------
# 5. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(model, X, y):
    predictions = model.predict(X)

    metrics = {
        "accuracy": accuracy_score(y, predictions),
        "macro_precision": precision_score(
            y, predictions, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y, predictions, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y, predictions, average="macro", zero_division=0
        )
    }

    return metrics, confusion_matrix(y, predictions).tolist()


# --------------------------------------------------
# 6. MLflow CONFIGURATION
# --------------------------------------------------

mlflow.set_tracking_uri(
    f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
)

mlflow.set_experiment("Network_Latency_Breach")

# --------------------------------------------------
# 7. DEFINE MODELS
# --------------------------------------------------

models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000,
        random_state=21
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=21
    )
}

results = []
trained_models = {}

# --------------------------------------------------
# 8. TRAIN BASELINE MODELS
# --------------------------------------------------

for model_name, estimator in models.items():

    print("\nTraining:", model_name)

    pipeline = make_pipeline(estimator)

    with mlflow.start_run(run_name=model_name):

        pipeline.fit(X_train, y_train)

        metrics, cm = evaluate_model(
            pipeline,
            X_val,
            y_val
        )

        mlflow.log_param("model", model_name)
        mlflow.log_param("data_versions", "V1 + V2")
        mlflow.log_param("random_state", 21)
        mlflow.log_metrics(metrics)

        # Save using Joblib instead of Skops
        artifact_path = MODEL_DIR / f"{model_name}.pkl"
        joblib.dump(pipeline, artifact_path)

        mlflow.log_artifact(str(artifact_path))

        results.append({
            "model": model_name,
            **metrics,
            "confusion_matrix": cm
        })

        trained_models[model_name] = pipeline

        print(model_name)
        print(metrics)
        print("Confusion matrix:", cm)


# --------------------------------------------------
# 9. RANDOM FOREST HYPERPARAMETER TUNING
# --------------------------------------------------

print("\nTuning Random Forest...")

rf_pipeline = make_pipeline(
    RandomForestClassifier(
        random_state=21,
        class_weight="balanced"
    )
)

parameter_grid = {
    "model__n_estimators": [200, 350],
    "model__max_depth": [None, 12],
    "model__min_samples_leaf": [1, 3]
}

grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=parameter_grid,
    scoring="f1_macro",
    cv=3,
    n_jobs=-1,
    verbose=1
)

with mlflow.start_run(run_name="RandomForest_Tuned"):

    grid_search.fit(X_train, y_train)

    best_rf = grid_search.best_estimator_

    rf_metrics, rf_cm = evaluate_model(
        best_rf,
        X_val,
        y_val
    )

    mlflow.log_param("model", "RandomForest")
    mlflow.log_param("data_versions", "V1 + V2")
    mlflow.log_params({
        key: str(value)
        for key, value in grid_search.best_params_.items()
    })
    mlflow.log_metrics(rf_metrics)

    rf_path = MODEL_DIR / "RandomForest_Tuned.pkl"
    joblib.dump(best_rf, rf_path)
    mlflow.log_artifact(str(rf_path))

    results.append({
        "model": "RandomForest_Tuned",
        **rf_metrics,
        "confusion_matrix": rf_cm
    })

    trained_models["RandomForest_Tuned"] = best_rf

    print("Best parameters:", grid_search.best_params_)
    print("Random Forest validation metrics:", rf_metrics)


# --------------------------------------------------
# 10. COMPARE MODELS AND SELECT BEST
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df[
    ["model", "accuracy", "macro_precision",
     "macro_recall", "macro_f1"]
].to_string(index=False))

best_model_name = results_df.loc[
    results_df["macro_f1"].idxmax(),
    "model"
]

best_model = trained_models[best_model_name]

print("\nBest model:", best_model_name)

# --------------------------------------------------
# 11. FINAL MODEL EVALUATION ON LOCKED TEST DATA
# --------------------------------------------------

def test_model(name, X, y):
    metrics, cm = evaluate_model(best_model, X, y)

    print(f"\n{name} TEST RESULTS")
    print(metrics)
    print("Confusion Matrix:", cm)

    return {
        "dataset": name,
        **metrics,
        "confusion_matrix": cm
    }


test_results = []

test_results.append(
    test_model("V1", v1_train[2], v1_train[5])
)

test_results.append(
    test_model("V2", v2_train[2], v2_train[5])
)

X_test_all = pd.concat(
    [v1_train[2], v2_train[2]],
    ignore_index=True
)
y_test_all = pd.concat(
    [v1_train[5], v2_train[5]],
    ignore_index=True
)

test_results.append(
    test_model("Pooled", X_test_all, y_test_all)
)

with open(REPORT_DIR / "test_results.json", "w") as file:
    json.dump(test_results, file, indent=4)

# --------------------------------------------------
# 12. SAVE FINAL PIPELINE
# --------------------------------------------------

final_model_path = MODEL_DIR / "final_model_pipeline.pkl"

joblib.dump(best_model, final_model_path)

print("\nFinal model saved at:", final_model_path)

# Log final model artifact and selected model details
with mlflow.start_run(run_name="Final_Selected_Model"):
    mlflow.log_param("selected_model", best_model_name)
    mlflow.log_param("data_versions", "V1 + V2")
    mlflow.log_artifact(str(final_model_path))
    mlflow.log_artifact(str(REPORT_DIR / "model_comparison.csv"))
    mlflow.log_artifact(str(REPORT_DIR / "test_results.json"))

# --------------------------------------------------
# 13. COMPLETION
# --------------------------------------------------

print("\n===================================")
print("NETWORK LATENCY MLOPS TRAINING DONE")
print("Selected model:", best_model_name)
print("Final model:", final_model_path)
print("===================================")
