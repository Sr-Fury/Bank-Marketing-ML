"""Reproduce the Bank Marketing benchmark from UCI's ordered bank-full.csv.

Run 'python bank_marketing.py --quick' for logistic regression only.
The notebook uses the same functions and adds plots, slides and a report.
"""

import argparse
import io
from pathlib import Path
import time
from urllib.request import urlopen
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

SEED = 42
URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "poutcome",
]
DERIVED = ["was_previously_contacted", "has_negative_balance", "has_any_loan"]
LR = "Logistic Regression"


def load_data(path=Path("data/bank-full.csv")):
    """Use a local file, or cache just the named CSV from UCI's nested archive."""
    path = Path(path)
    if path.is_file():
        raw = path.read_bytes()
    else:
        print("Downloading bank-full.csv from UCI ...")
        with urlopen(URL, timeout=90) as response:
            archive = response.read()
        with ZipFile(io.BytesIO(archive)) as outer:
            bank = outer.read("bank.zip")
        with ZipFile(io.BytesIO(bank)) as inner:
            raw = inner.read("bank-full.csv")
    df = pd.read_csv(io.BytesIO(raw), sep=";")
    expected = set(NUMERIC + CATEGORICAL + ["duration", "y"])
    if set(df.columns) != expected or len(df) != 45211:
        raise ValueError("Expected the original 45,211-row bank-full.csv with 17 columns.")
    if df.isna().any().any() or set(df.y) != {"yes", "no"}:
        raise ValueError("Missing cells or invalid target. Check the source CSV.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return df


def ordered_split(raw):
    """Preserve row order, remove the post-call measurement and encode the label."""
    data = raw.drop(columns="duration").copy()
    data["y"] = data["y"].map({"no": 0, "yes": 1})
    i, j = int(0.70 * len(data)), int(0.85 * len(data))
    return data.iloc[:i].copy(), data.iloc[i:j].copy(), data.iloc[j:].copy()


def features(frame):
    """Return the 15 pre-call inputs plus 3 flags in the archived model's schema."""
    x = frame.drop(columns=["y", "duration"], errors="ignore").copy()
    x["was_previously_contacted"] = x.pdays.ne(-1).astype(int)
    x["has_negative_balance"] = x.balance.lt(0).astype(int)
    x["has_any_loan"] = (x.housing.eq("yes") | x.loan.eq("yes")).astype(int)
    return x


def outcome_rates(train):
    """Descriptive 95% Wilson intervals for the training observations."""
    groups = train.groupby("poutcome").y.agg(rows="size", subscribed="sum")
    n, k = groups.rows, groups.subscribed
    z = 1.959963984540054
    p = k / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    radius = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return groups.assign(rate=p, lower=center-radius, upper=center+radius).reset_index()


def pipeline(clf, derived=True, select=False):
    """Fit the encoders anew inside every training fold."""
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC + (DERIVED if derived else [])),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    steps = [("pre", pre)]
    if select:
        steps.append(("select", SelectKBest(f_classif, k=15)))
    return Pipeline(steps + [("clf", clf)])


def logistic(weight="balanced", c=1.0):
    return LogisticRegression(C=c, class_weight=weight, max_iter=1000, random_state=SEED)


def candidates():
    return {
        "Dummy Classifier": DummyClassifier(strategy="most_frequent"),
        LR: logistic(),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Linear SVM": LinearSVC(class_weight="balanced", dual=False, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=8,
                                               class_weight="balanced", random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=4,
                                                       random_state=SEED),
    }


def get_scores(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def metrics(y, predicted, scores):
    return {
        "Accuracy": accuracy_score(y, predicted),
        "Precision": precision_score(y, predicted, zero_division=0),
        "Recall": recall_score(y, predicted, zero_division=0),
        "F1-Score": f1_score(y, predicted, zero_division=0),
        "ROC-AUC": roc_auc_score(y, scores),
        "Average Precision": average_precision_score(y, scores),
    }


def benchmark(x, y, vx, vy, quick=False):
    """Rank by validation only. The test partition is deliberately absent."""
    models, rows = {}, []
    folds = TimeSeriesSplit(n_splits=3)
    choices = {LR: logistic()} if quick else candidates()
    best_params = {}
    if not quick:
        choices["Optimized Random Forest"] = RandomForestClassifier(
            class_weight="balanced", random_state=SEED
        )
    for name, classifier in choices.items():
        model = pipeline(classifier)
        if name == "Optimized Random Forest":
            grid = {"clf__n_estimators": [50, 100], "clf__max_depth": [6, 10]}
            search = GridSearchCV(model, grid, scoring="f1", cv=folds, n_jobs=2, error_score="raise")
            search.fit(x, y)
            best_params = search.best_params_
            model, fit_seconds = search.best_estimator_, search.refit_time_
            cv_mean = search.best_score_
            cv_std = search.cv_results_["std_test_score"][search.best_index_]
        else:
            start = time.perf_counter()
            model.fit(x, y)
            fit_seconds = time.perf_counter() - start
            cv = cross_val_score(model, x, y, cv=folds, scoring="f1", n_jobs=2, error_score="raise")
            cv_mean, cv_std = cv.mean(), cv.std()
        train_preds = model.predict(x)
        start = time.perf_counter()
        preds = model.predict(vx)
        predict_seconds = time.perf_counter() - start
        result = metrics(vy, preds, get_scores(model, vx))
        score = (0.5 * result["F1-Score"] + 0.3 * result["Average Precision"]
                 + 0.2 * result["ROC-AUC"])
        rows.append({
            "Model": name, "Train Accuracy": accuracy_score(y, train_preds),
            "Train F1": f1_score(y, train_preds, zero_division=0), **result,
            "CV Mean F1": cv_mean, "CV Std": cv_std, "Train Time (s)": fit_seconds,
            "Prediction Time (s)": predict_seconds, "Selection Score": score,
        })
        models[name] = model
        print(f"{name:25}  Validation F1 {result['F1-Score']:.4f}   Score {score:.4f}")
    table = pd.DataFrame(rows).sort_values("Selection Score", ascending=False, ignore_index=True)
    return models, table, best_params


def experiments(x, y, vx, vy):
    """Explore changes to logistic regression separately from the model ranking."""
    variants = {
        "Balanced LR": pipeline(logistic()),
        "Unbalanced LR": pipeline(logistic(weight=None)),
        "Without engineered features": pipeline(logistic(), derived=False),
        "Stronger regularization": pipeline(logistic(c=0.01)),
        "Feature selection": pipeline(logistic(), select=True),
    }
    rows = []
    for name, model in variants.items():
        model.fit(x, y)
        m = metrics(vy, model.predict(vx), get_scores(model, vx))
        rows.append({"Experiment": name, "Accuracy": m["Accuracy"], "Precision": m["Precision"],
                     "Recall": m["Recall"], "F1": m["F1-Score"], "AP": m["Average Precision"]})
    return pd.DataFrame(rows)


def threshold_table(model, vx, vy):
    """Aggregate validation outcomes, keeping all individual records private."""
    scores = model.predict_proba(vx)[:, 1]
    rows = []
    for i in range(101):
        threshold = i / 100
        predicted = scores > threshold
        tn, fp, fn, tp = confusion_matrix(vy, predicted, labels=[0, 1]).ravel()
        rows.append({"Threshold": threshold, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    return pd.DataFrame(rows)


def explain(model, vx, vy):
    perm = permutation_importance(model, vx, vy, scoring="f1", n_repeats=5,
                                  random_state=SEED, n_jobs=2)
    return pd.DataFrame({
        "Feature": vx.columns, "Importance": perm.importances_mean, "Std": perm.importances_std,
    }).sort_values("Importance", ascending=False, ignore_index=True)


def evaluate(model, x, y):
    predicted = model.predict(x)
    return predicted, metrics(y, predicted, get_scores(model, x)), confusion_matrix(y, predicted)


def run(data, out, quick=False):
    raw = load_data(data)
    train, val, test = ordered_split(raw)
    x, vx = features(train), features(val)
    models, comparison, params = benchmark(x, train.y, vx, val.y, quick)
    name = comparison.iloc[0]["Model"]
    winner = models[name]
    out.mkdir(exist_ok=True, parents=True)
    comparison.to_csv(out / "Model_Comparison.csv", index=False)
    outcome_rates(train).to_csv(out / "Previous_Outcome.csv", index=False)
    threshold_table(models[LR], vx, val.y).to_csv(out / "Validation_Thresholds.csv", index=False)
    if not quick:
        print("Best forest parameters", params)
        experiments(x, train.y, vx, val.y).to_csv(out / "Optimization_Experiments.csv", index=False)
        explain(winner, vx, val.y).to_csv(out / "Feature_Importance.csv", index=False)
    _, test_result, matrix = evaluate(winner, features(test), test.y)
    pd.DataFrame([test_result]).to_csv(out / "Test_Results.csv", index=False)
    joblib.dump(winner, out / "Trained_Model.joblib")
    print("Model", name)
    print(pd.Series(test_result).round(6).to_string())
    print("Test confusion matrix (rows = actual, columns = predicted)")
    print(matrix)
    print("Saved to", out.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/bank-full.csv"),
                        help="Local bank-full.csv or cache location for the original UCI CSV")
    parser.add_argument("--quick", action="store_true", help="Run balanced logistic regression only")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, Path("quick_run" if args.quick else "outputs"), args.quick)
