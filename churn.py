"""Compare churn decisions by estimated cost on a held-out split."""
import argparse

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

NUM = [
    "tenure_months", "orders_last_90d", "avg_order_value",
    "days_since_last_order", "complaints", "support_tickets",
    "discount_used_pct", "prime_member", "app_rating_given",
]
CAT = ["city_tier", "device"]
SEED = 42
FN_COST, FP_COST = 1800, 150


def demo_data(n=1500, seed=SEED):
    """Generate fictional customers. No rows from the course dataset are used."""
    rng = np.random.default_rng(seed)
    gap = rng.integers(1, 100, n)
    complaints = rng.poisson(0.6, n)
    orders = rng.poisson(np.clip(9 - gap / 12, 0.5, None))
    prime = rng.binomial(1, 0.27, n)
    rating = rng.integers(1, 6, n).astype(float)
    logit = -0.4 + 0.032 * (gap - 50) + 0.55 * complaints - 0.11 * orders
    logit -= 0.9 * prime + 0.32 * (rating - 3)
    outcome = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    rating[rng.random(n) < 0.12] = np.nan
    return pd.DataFrame({
        "tenure_months": rng.integers(1, 61, n),
        "orders_last_90d": orders,
        "avg_order_value": rng.lognormal(6.4, 0.45, n).round(2),
        "days_since_last_order": gap,
        "complaints": complaints,
        "support_tickets": complaints + rng.poisson(0.5, n),
        "discount_used_pct": rng.uniform(0, 40, n).round(2),
        "prime_member": prime,
        "app_rating_given": rating,
        "city_tier": rng.choice(["Tier-1", "Tier-2", "Tier-3"], n),
        "device": rng.choice(["Android", "iOS", "Web"], n),
        "churn": outcome,
    })


def business_metrics(y_true, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "cost_rs": int(FN_COST * fn + FP_COST * fp),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "alerts": int(tp + fp),
    }


def predictions(probability, threshold):
    return (np.asarray(probability) >= threshold).astype(int)


def choose_threshold(y_valid, probability):
    # Include a cutoff above 1 so the grid can choose "alert nobody."
    grid = np.r_[np.linspace(0, 1, 101), 1.01]
    candidates = []
    for t in grid:
        m = business_metrics(y_valid, predictions(probability, t))
        candidates.append((m["cost_rs"], m["alerts"], abs(t - 0.5), float(t)))
    cost, alerts, _, threshold = min(candidates)
    return threshold, cost, alerts


def pipeline(estimator):
    preprocessor = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
        ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                    OneHotEncoder(handle_unknown="ignore")), CAT),
    ])
    return make_pipeline(preprocessor, estimator)


def run(df):
    required = set(NUM + CAT + ["churn"])
    if missing := sorted(required.difference(df.columns)):
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if df["churn"].isna().any() or set(df["churn"].unique()) != {0, 1}:
        raise ValueError("churn must contain both 0 and 1, with no missing values.")
    if "customer_id" in df and df["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs: use a group-aware split for repeated customers.")
    X, y = df[NUM + CAT], df["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED,
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED,
    )

    candidates = {
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=11),
        "SVM": SVC(probability=True, random_state=SEED),
        "Decision tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
    }
    fitted, rows = {}, []
    for name, estimator in candidates.items():
        model = pipeline(estimator).fit(X_train, y_train)
        prob = model.predict_proba(X_valid)[:, 1]
        threshold, cost, alerts = choose_threshold(y_valid, prob)
        rows.append({"model": name, "cutoff": threshold, "cost_rs": cost,
                     "alerts": alerts, "roc_auc": roc_auc_score(y_valid, prob)})
        fitted[name] = model

    validation = pd.DataFrame(rows).sort_values(
        ["cost_rs", "alerts", "roc_auc", "model"], ascending=[True, True, False, True],
    ).reset_index(drop=True)
    winner = validation.iloc[0]
    winner_name, threshold = str(winner["model"]), float(winner["cutoff"])
    prob_test = fitted[winner_name].predict_proba(X_test)[:, 1]

    baseline = DummyClassifier(strategy="constant", constant=0).fit(X_train, y_train)
    policies = [
        ("No outreach", baseline.predict(X_test)),
        ("Alert everyone", np.ones(len(y_test), dtype=int)),
        ("Selected model at 0.50", predictions(prob_test, 0.50)),
        ("Selected model at validation cutoff", predictions(prob_test, threshold)),
    ]
    test = pd.DataFrame([{"policy": name, **business_metrics(y_test, pred)}
                         for name, pred in policies])
    info = {
        "train": len(y_train), "validation": len(y_valid), "test": len(y_test),
        "model": winner_name, "cutoff": threshold,
        "test_roc_auc": roc_auc_score(y_test, prob_test),
        "test_average_precision": average_precision_score(y_test, prob_test),
    }
    return info, validation, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="Optional private course CSV (not part of the repo).")
    args = parser.parse_args()
    df = pd.read_csv(args.csv) if args.csv else demo_data()
    print("Data:", "local CSV" if args.csv else "synthetic demo")
    info, validation, test = run(df)
    print("Rows:", ", ".join(f"{name}={info[name]}" for name in ("train", "validation", "test")))
    print("\nModel and threshold selection (validation only):")
    print(validation.round(3).to_string(index=False))
    print(f"\nSelected: {info['model']} | cutoff {info['cutoff']:.2f}")
    print(f"Holdout ROC-AUC: {info['test_roc_auc']:.3f} | Average precision: {info['test_average_precision']:.3f}")
    print("\nHoldout policy comparison (cost in INR):")
    print(test.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
