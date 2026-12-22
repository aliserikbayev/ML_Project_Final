"""Separate CatBoost models for abnormality and conditional event type."""
import argparse

import numpy as np
from sklearn.impute import SimpleImputer

from .data import ARTIFACTS, EVENTS, PIN, SENSORS
from .evaluation import summarize
from .event_selection import choose_threshold, objective, rank
from .event_study import reference, run
from .features import FEATURES, LOCAL
from .model import predict
from .train import collect, fit

DESTINATION = ARTIFACTS / "two_stage"
VIEWS = {"existing": FEATURES, "local": LOCAL,
         "combined": list(dict.fromkeys(FEATURES + LOCAL))}
PAIRS = {"split_control": ("existing", "existing"),
         "local_detector": ("local", "existing"),
         "local_both": ("local", "local"),
         "combined_both": ("combined", "combined")}
CANDIDATES = ("local_detector", "local_both", "combined_both")


def component(x, y, view, binary):
    from catboost import CatBoostClassifier

    # The event classifier learns only from abnormal windows, including transients.
    # Each component has its own training medians and explanation background.
    if binary:
        target = (y != 0).astype(int)
        background = target == 0
    else:
        x, target = x.loc[y != 0], y[y != 0]
        background = np.ones(len(target), dtype=bool)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    data = imputer.fit_transform(x[VIEWS[view]])
    weights = np.sqrt(len(target) / np.bincount(target)[target])
    estimator = CatBoostClassifier(iterations=80, depth=5, learning_rate=0.12,
                                   random_seed=42, thread_count=2, verbose=False,
                                   allow_writing_files=False)
    estimator.fit(data, target, sample_weight=weights / weights.mean())
    means = {}
    for sensor in SENSORS:
        values = x.loc[background, f"{sensor}:mean"].dropna()
        means[sensor] = float(values.median()) if len(values) else None
    return dict(classifier=estimator, imputer=imputer, view=view,
                reference=np.median(data[background], axis=0), reference_means=means)


def develop(original, expanded):
    models = {"baseline": reference(original)}
    profiles, results, traces = {}, {}, {}
    train = [r for r in expanded if r["split"] == "train"]
    validation = [r for r in expanded if r["split"] == "validation"]
    x, y, _, profiles["train"] = collect(train, training=True, local=True)
    if set(y) != set(EVENTS):
        raise ValueError("Two-stage training requires all ten classes")
    y = y.astype(int)
    vx, vy, records, profiles["validation"] = collect(validation, local=True)
    control = models["baseline"]
    base = summarize(records, *predict(control, vx), control["threshold"])
    results["baseline"] = dict(validation=base)
    limit = base["false_alerts_per_normal_well_hour"]
    models["joint"] = fit("catboost", x, y)
    cache = {}

    def get(view, binary):
        key = view, binary
        if key not in cache:
            print("Fitting", view, "detector" if binary else "event classifier", flush=True)
            cache[key] = component(x, y, view, binary)
        return cache[key]

    for name, (gate_view, type_view) in PAIRS.items():
        models[name] = dict(get(type_view, False), gate=get(gate_view, True),
                            source_commit=PIN, name=name, local=True)

    for name in ("joint", *PAIRS):
        bundle = models[name]
        scores, types = predict(bundle, vx)
        val, traces[name] = choose_threshold(records, vy, scores, types, limit)
        bundle["threshold"] = val["threshold"]
        results[name] = dict(validation=val)
        print("Validation", name, objective(val), flush=True)

    winner = max(CANDIDATES, key=lambda n: rank(results[n]["validation"]))
    return winner, models, results, traces, profiles


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow", action="store_true", help="Track both classifiers in one bundle")
    run(parser.parse_args().mlflow, developer=develop, destination=DESTINATION, two_stage=True)
