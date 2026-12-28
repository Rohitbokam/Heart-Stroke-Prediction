"""Deterministic ML demonstration using exclusively artificial observations.

The target is a made-up rule with random noise, not a disease outcome.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
FEATURES = ["feature_a", "feature_b", "feature_c"]
EXAMPLES = {"A": [0.2, -0.5, 1.0], "B": [1.1, 0.6, -0.3], "C": [-1.4, 1.0, 0.4]}


def synthetic_data():
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(600, len(FEATURES)))
    y = (x[:, 0] + 0.5 * x[:, 1] - 0.2 * x[:, 2]
         + rng.normal(scale=0.55, size=len(x)) > 0).astype(int)
    return pd.DataFrame(x, columns=FEATURES), y


def run_experiment():
    x, y = synthetic_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=SEED, stratify=y)
    classifiers = {
        "Logistic regression": LogisticRegression(random_state=SEED),
        "Decision tree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "SVM": SVC(random_state=SEED),
        "KNN": KNeighborsClassifier(),
        "AdaBoost": AdaBoostClassifier(random_state=SEED),
    }
    results, models = [], {}
    for name, classifier in classifiers.items():
        model = make_pipeline(StandardScaler(), classifier)
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        results.append({"model": name,
                        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, pred)), 4),
                        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist()})
        models[name] = model
    model = models["Logistic regression"]
    examples = {name: {"features": values, "label": int(model.predict(
        pd.DataFrame([values], columns=FEATURES))[0])}
                for name, values in EXAMPLES.items()}
    return {"seed": SEED, "training_rows": len(x_train), "test_rows": len(x_test),
            "results": results, "examples": examples,
            "notice": "Artificial labels; no medical interpretation or clinical validation."}


if __name__ == "__main__":
    import json
    print(json.dumps(run_experiment(), indent=2))
