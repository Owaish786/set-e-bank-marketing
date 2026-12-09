"""Train the SET E models. Run from the project folder."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, make_scorer)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
SEED = 42


def make_pipeline(num, cat, model):
    numeric = Pipeline([("missing", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("missing", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    transform = ColumnTransformer([("numeric", numeric, num), ("category", categorical, cat)])
    return Pipeline([("preprocess", transform), ("model", model)])


def save_exploration(frame):
    """Summarize only the training portion so the test records stay held out."""
    profile = pd.DataFrame({
        "type": frame.dtypes.astype(str),
        "non_null": frame.count(),
        "missing": frame.isna().sum(),
        "unique": frame.nunique(),
        "unknown": frame.eq("unknown").sum(),
    })
    profile.to_csv(OUT / "column_profile.csv", index_label="feature")
    frame.describe(include="number").T.to_csv(OUT / "numeric_summary.csv", index_label="feature")
    counts = frame["y"].value_counts().reindex(["yes", "no"])
    summaries = {"outcomes": counts}
    titles = {"outcomes": "Term deposit decisions", "contact": "Subscription rate by channel",
              "occupation": "Subscription rate by occupation"}
    for field, name in [("contact", "contact"), ("job", "occupation")]:
        summary = frame.groupby(field)["y"].agg(
            contacts="size", subscribers=lambda s: s.eq("yes").sum()
        )
        summary["rate"] = summary["subscribers"] / summary["contacts"]
        summary.to_csv(OUT / f"{name}_rates.csv")
        summaries[name] = summary["rate"].sort_values()
    for name, values in summaries.items():
        is_count = name == "outcomes"
        plotted = values if is_count else values * 100
        fig, ax = plt.subplots(figsize=(8.3, max(3.4, len(plotted) * 0.41 + 1.6)))
        bars = ax.barh(plotted.index.astype(str), plotted, color="#477482", height=0.58)
        ax.bar_label(bars, labels=[f"{v:,.0f}" if is_count else f"{v:.1f}%" for v in plotted],
                     padding=5)
        ax.set_xlim(0, max(plotted) * 1.22)
        ax.set_title(titles[name], loc="left", weight="bold", pad=14)
        ax.set_xlabel(f"{'Contacts' if is_count else 'Share subscribing (%)'} · training split (n={len(frame):,})")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.png", dpi=130)
        plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    frame = pd.read_csv(ROOT / "data/bank-additional.csv", sep=";")
    if frame.shape != (4119, 21) or set(frame.y.unique()) != {"yes", "no"}:
        raise ValueError("Expected the UCI bank-additional.csv subset, with 4,119 rows and yes/no labels.")
    x = frame.drop(columns=["duration", "y"])
    y = frame.y.eq("yes").astype(int)
    train, test = train_test_split(x.index, stratify=y, test_size=.2, random_state=SEED)
    save_exploration(frame.loc[train])
    num = list(x.select_dtypes(include="number").columns)
    cat = [c for c in x if c not in num]
    models = {
        "Dummy baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(max_iter=2000, C=1.0, random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=6, random_state=SEED, n_jobs=1),
    }
    scoring = {"accuracy": "accuracy", "ap": "average_precision",
               "precision": make_scorer(precision_score, zero_division=0),
               "recall": make_scorer(recall_score, zero_division=0),
               "f1": make_scorer(f1_score, zero_division=0)}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    comparison = {}
    for name, model in models.items():
        pipe = make_pipeline(num, cat, model)
        scores = cross_validate(pipe, x.loc[train], y.loc[train], cv=folds, scoring=scoring, error_score="raise")
        comparison[name] = {metric: {"mean": float(np.mean(scores["test_"+metric])),
                                      "sd": float(np.std(scores["test_"+metric])),
                                      "folds": scores["test_"+metric].tolist()} for metric in scoring}
    winner = max(comparison, key=lambda name: comparison[name]["ap"]["mean"])
    selected = make_pipeline(num, cat, models[winner])
    # Illustrate workload using out-of-fold training scores. The final test cutoff stays at 0.50.
    validation_probability = cross_val_predict(
        selected, x.loc[train], y.loc[train], cv=folds, method="predict_proba"
    )[:, 1]
    workload = []
    for cutoff in (0.50, 0.25):
        flagged = validation_probability >= cutoff
        workload.append({"threshold": cutoff, "calls": int(flagged.sum()),
                         "subscribers_reached": int(y.loc[train][flagged].sum())})
    final = selected.fit(x.loc[train], y.loc[train])
    prob = final.predict_proba(x.loc[test])[:, 1]
    pred = (prob >= .5).astype(int)
    actual = y.loc[test]
    metrics = {"accuracy":accuracy_score(actual,pred),"precision":precision_score(actual,pred,zero_division=0),
               "recall":recall_score(actual,pred),"f1":f1_score(actual,pred),"ap":average_precision_score(actual,prob),
               "matrix":confusion_matrix(actual,pred,labels=[0,1]).tolist()}
    results = {"winner":winner,"comparison":comparison,"test":metrics,"n_train":len(train),"n_test":len(test),
               "train_yes":int(y.loc[train].sum()),"test_yes":int(actual.sum()),"numeric":num,"categorical":cat}
    results["training_threshold_comparison"] = workload
    # Report the first miss in the fixed held-out order as a reproducible example.
    misses = np.flatnonzero((pred == 0) & (actual.to_numpy() == 1))
    if len(misses):
        i = int(misses[0])
        results["first_missed_subscription"] = {
            "data_row_1_based": int(test[i] + 1), "probability": float(prob[i]),
            "threshold": 0.5, "prediction": "no", "actual": "yes",
        }
    (OUT/"metrics.json").write_text(json.dumps(results, indent=2))
    joblib.dump(final, OUT/"model.joblib", compress=3)
    # A synthetic example uses typical training values, rather than an individual's record.
    record = {key: (float(x.loc[train,key].median()) if key in num else str(x.loc[train,key].mode()[0])) for key in x}
    for key in ["age","campaign","pdays","previous"]:
        record[key] = int(record[key])
    (ROOT/"example.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({"selected":winner,"test":metrics},indent=2))

if __name__ == "__main__":
    main()
