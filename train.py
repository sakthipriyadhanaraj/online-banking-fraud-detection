"""Train and evaluate a fraud classification pipeline on a labeled CSV."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from prediction import FraudDecision
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["type", "amount", "step"]
TARGET = "isFraud"
SEED = 42
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "fraud_pipeline.joblib"


def load_dataset(path):
    frame = pd.read_csv(path, usecols=FEATURES + [TARGET])
    if frame.isna().any().any():
        raise ValueError("Dataset contains missing values in required columns.")
    if set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("isFraud must contain both binary labels 0 and 1.")
    return frame


def balance_training(frame, max_majority_ratio=10):
    """Keep all fraud examples and sample legitimate examples in training only."""
    minority = frame[frame[TARGET] == 1]
    majority = frame[frame[TARGET] == 0]
    count = min(len(majority), max_majority_ratio * len(minority))
    sampled = majority.sample(n=count, random_state=SEED)
    return pd.concat([minority, sampled]).sample(frac=1, random_state=SEED)


def make_pipeline(estimator):
    preprocessing = ColumnTransformer([
        ("transaction_type", OneHotEncoder(handle_unknown="ignore"), ["type"]),
        ("numeric", StandardScaler(), FEATURES[1:]),
    ])
    return Pipeline([("preprocessing", preprocessing), ("classifier", estimator)])


def evaluate(model, frame, threshold=None):
    x, y = frame[FEATURES], frame[TARGET]
    scores = model.predict_proba(x)[:, list(model.classes_).index(1)]
    predicted = model.predict(x) if threshold is None else (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "fraud_precision": float(precision),
        "fraud_recall": float(recall),
        "fraud_f1": float(f1),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def choose_threshold(model, frame):
    """Choose a fraud-class F1 operating point using validation labels only."""
    scores = model.predict_proba(frame[FEATURES])[:, list(model.classes_).index(1)]
    precision, recall, thresholds = precision_recall_curve(frame[TARGET], scores)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[int(np.argmax(f1))])


def class_counts(frame):
    return {str(key): int(value) for key, value in frame[TARGET].value_counts().items()}


def train(dataset, output=DEFAULT_MODEL):
    data = load_dataset(dataset)
    train_set, holdout = train_test_split(
        data, test_size=0.30, stratify=data[TARGET], random_state=SEED
    )
    validation_set, test_set = train_test_split(
        holdout, test_size=0.5, stratify=holdout[TARGET], random_state=SEED
    )
    balanced = balance_training(train_set)

    candidates = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", max_depth=12,
                                                min_samples_leaf=5, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                               max_depth=16, min_samples_leaf=5,
                                               random_state=SEED, n_jobs=-1),
    }
    models = {}
    validation = {}
    for name, estimator in candidates.items():
        model = make_pipeline(estimator)
        model.fit(balanced[FEATURES], balanced[TARGET])
        models[name] = model
        validation[name] = evaluate(model, validation_set)

    # Select using validation data only; never select a model using test results.
    best_name = max(validation, key=lambda name: validation[name]["average_precision"])
    selected = models[best_name]
    threshold = choose_threshold(selected, validation_set)
    report = {
        "dataset_distribution": class_counts(data),
        "training_distribution_before_sampling": class_counts(train_set),
        "training_distribution_after_sampling": class_counts(balanced),
        "validation_distribution": class_counts(validation_set),
        "test_distribution": class_counts(test_set),
        "selection_metric": "average_precision",
        "validation_metrics": validation,
        "selected_model": best_name,
        "threshold_selection": "validation fraud-class F1",
        "decision_threshold": threshold,
        "selected_validation_metrics": evaluate(selected, validation_set, threshold),
        "default_threshold_test_metrics": evaluate(selected, test_set),
        "test_metrics": evaluate(selected, test_set, threshold),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(FraudDecision(selected, threshold), output)
    output.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, help="Path to the labeled transaction CSV")
    parser.add_argument("--kaggle", action="store_true", help="Download the public PaySim dataset from Kaggle")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    if (args.dataset is None) == (not args.kaggle):
        parser.error("Provide either a CSV path or --kaggle.")
    if args.kaggle:
        from download_dataset import download_paysim
        args.dataset = download_paysim()
    print(json.dumps(train(args.dataset, args.output), indent=2))
