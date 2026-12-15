"""Trains the failure predictor on the heartbeats recorded by the data runs.

    python ml/predictor/train_predictor.py

Label: the worker goes offline within the next 30 simulated minutes. It is taken from the
power timeline, which the master never sees. Runs are split by seed, so no run is in two
sets: the last run is the final test, the one before it chooses the model and its threshold,
and all earlier runs train.
"""
import csv
import glob
import json
import os
import re
import sys

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path += [os.path.join(ROOT, "master"), os.path.join(ROOT, "simulator")]
from features import FEATURES, make_features  # noqa: E402
from power import build_timeline, minutes_to_next_scheduled_cut  # noqa: E402

HORIZON_MIN = 30
TIMELINE_MINUTES = 48 * 60
LOGS = os.path.join(ROOT, "data", "logs")
OUT = os.path.join(ROOT, "ml", "predictor", "model")
RESULTS = os.path.join(ROOT, "ml", "predictor", "results.json")


def load_run(folder):
    """Features and labels for every heartbeat of one data run."""
    scenario, seed = re.search(r"data-(\w+)-seed(\d+)$", folder).groups()
    beats = {}
    with open(os.path.join(folder, "heartbeats.csv")) as f:
        for row in csv.DictReader(f):
            beats.setdefault(row["worker"], []).append(row)
    x, y, battery_rule = [], [], []
    for worker, rows in beats.items():
        timeline = build_timeline(int(worker.split("-")[1]), int(seed), scenario, TIMELINE_MINUTES)
        history = []
        for row in rows:
            beat = {"sim_min": float(row["sim_min"]), "battery": float(row["battery"]), "grid_on": row["grid_on"] == "1",
                    "cpu": float(row["cpu"]), "delay_s": float(row["delay_s"])}
            history.append(beat)
            minute = int(beat["sim_min"])
            x.append(make_features(history, minutes_to_next_scheduled_cut(timeline, minute)))
            y.append(int(not all(timeline.online[minute + 1:minute + 1 + HORIZON_MIN])))
            battery_rule.append(int(not beat["grid_on"] and beat["battery"] < 20))  # what S2 does
    return int(seed), np.array(x, dtype=float), np.array(y), np.array(battery_rule)


def scores(y, predicted, probability=None):
    result = {"precision": precision_score(y, predicted, zero_division=0), "recall": recall_score(y, predicted),
              "f1": f1_score(y, predicted)}
    if probability is not None:
        result["average_precision"] = average_precision_score(y, probability)
    return {k: round(float(v), 4) for k, v in result.items()}


def best_threshold(y, probability):
    """The threshold with the highest F1 on the validation runs."""
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    return float(max(thresholds, key=lambda t: f1_score(y, probability >= t)))


def main():
    runs = sorted((load_run(folder) for folder in glob.glob(os.path.join(LOGS, "data-*-seed*"))), key=lambda r: r[0])
    if len(runs) < 4:
        sys.exit(f"Need at least 4 data runs, found {len(runs)}")
    joined = lambda part: [np.concatenate(a) for a in zip(*[r[1:] for r in part])]  # noqa: E731
    (x_train, y_train, _), (x_val, y_val, _), (x_test, y_test, rule_test) = (
        joined(runs[:-2]), joined(runs[-2:-1]), joined(runs[-1:]))
    print(f"heartbeats: train {len(y_train)}, validation {len(y_val)}, test {len(y_test)}; "
          f"share going offline within {HORIZON_MIN} min: {y_train.mean():.3f}")

    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                                                random_state=0, n_jobs=-1),
    }
    report = {"horizon_min": HORIZON_MIN, "features": FEATURES, "rows": {"train": len(y_train), "validation": len(y_val),
                                                                         "test": len(y_test)}, "models": {}}
    for name, model in models.items():
        model.fit(x_train, y_train)
        p_val, p_test = model.predict_proba(x_val)[:, 1], model.predict_proba(x_test)[:, 1]
        threshold = best_threshold(y_val, p_val)
        report["models"][name] = {"threshold": threshold, "validation": scores(y_val, p_val >= threshold, p_val),
                                  "test": scores(y_test, p_test >= threshold, p_test)}
        print(name, report["models"][name])
    report["battery_rule_test"] = scores(y_test, rule_test)
    chosen = max(models, key=lambda n: report["models"][n]["validation"]["average_precision"])  # chosen on validation only
    report["chosen"] = chosen
    forest = models["random_forest"]
    report["random_forest_importance"] = dict(sorted(
        ((f, round(float(v), 4)) for f, v in zip(FEATURES, forest.feature_importances_)), key=lambda kv: -kv[1]))
    print("battery rule (S2) on test:", report["battery_rule_test"])
    print("chosen:", chosen)

    os.makedirs(OUT, exist_ok=True)
    model = models[chosen]
    if chosen == "random_forest":
        model.set_params(n_jobs=1)  # the master predicts one heartbeat at a time
    joblib.dump({"model": model, "threshold": report["models"][chosen]["threshold"], "features": FEATURES},
                os.path.join(OUT, "predictor.joblib"))
    with open(RESULTS, "w") as f:
        json.dump(report, f, indent=2)
    print("Saved", os.path.join(OUT, "predictor.joblib"), "and", RESULTS)


if __name__ == "__main__":
    main()
