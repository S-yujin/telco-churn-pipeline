"""Reproduce the Telco churn preprocessing and model comparison."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
SEED = 42
BASE = ["tenure", "MonthlyCharges", "SeniorCitizen"]
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
EXTRAS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
          "StreamingTV", "StreamingMovies"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", *EXTRAS, "Contract",
    "PaperlessBilling", "PaymentMethod",
]
DERIVED = ["ServiceCount", "MonthlyPerService"]
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")

# Entries specify numeric imputation, encoding, scaling, k and derived features.
EXPERIMENTS = {
    "Base": None,
    "Exp-1": ("mean", "onehot", StandardScaler, "all", True),
    "Exp-2": ("median", "ordinal", MinMaxScaler, 10, True),
    "Exp-3": ("most_frequent", "onehot", RobustScaler, 10, True),
    "Median only": ("median", "onehot", StandardScaler, "all", True),
    "Mode only": ("most_frequent", "onehot", StandardScaler, "all", True),
    "Ordinal only": ("mean", "ordinal", StandardScaler, "all", True),
    "MinMax only": ("mean", "onehot", MinMaxScaler, "all", True),
    "Robust only": ("mean", "onehot", RobustScaler, "all", True),
    "Exp-2 all": ("median", "ordinal", MinMaxScaler, "all", True),
    "Exp-3 all": ("most_frequent", "onehot", RobustScaler, "all", True),
    "No derived": ("mean", "onehot", StandardScaler, "all", False),
}


def derive(frame):
    service_count = (
        frame[EXTRAS].eq("Yes").sum(axis=1)
        + frame["PhoneService"].eq("Yes").astype(int)
        + frame["InternetService"].isin(["DSL", "Fiber optic"]).astype(int)
    )
    return frame.assign(
        ServiceCount=service_count,
        MonthlyPerService=frame["MonthlyCharges"].div(service_count.clip(lower=1)),
    )


def pipeline(config, model):
    if config is None:
        return Pipeline([
            ("prepare", ColumnTransformer([("base", "passthrough", BASE)])),
            ("model", model),
        ])
    imputation, encoding, scaler, k, derived = config
    encoder = {
        "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    }[encoding]
    numeric = Pipeline([("fill", SimpleImputer(strategy=imputation)), ("scale", scaler())])
    categorical = Pipeline([("fill", SimpleImputer(strategy="most_frequent")), ("encode", encoder)])
    return Pipeline([
        ("derive", FunctionTransformer(derive if derived else None, feature_names_out=None)),
        ("prepare", ColumnTransformer([
            ("num", numeric, NUMERIC + (DERIVED if derived else [])),
            ("cat", categorical, CATEGORICAL),
        ], verbose_feature_names_out=False)),
        ("select", SelectKBest(f_classif, k=k)),
        ("model", model),
    ])


def eda(train, out):
    train = train.assign(Churn=train["Churn"].astype(int))
    numeric = train[NUMERIC + ["SeniorCitizen", "Churn"]]
    numeric.corr().to_csv(out / "correlations.csv")
    train.isna().mean().mul(100).rename("missing_pct").to_csv(out / "missing.csv")
    measures = {}
    for name in ("tenure", "MonthlyCharges", "TotalCharges"):
        column = train[name].dropna()
        q1, q3 = column.quantile([.25, .75])
        iqr = q3 - q1
        measures[name] = {
            "median": float(column.median()), "max": float(column.max()),
            "lower": q1 - 1.5 * iqr, "upper": q3 + 1.5 * iqr,
            "outliers": int(((column < q1 - 1.5 * iqr) | (column > q3 + 1.5 * iqr)).sum()),
        }
    sns.set_theme(style="whitegrid", palette="deep")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    sns.histplot(data=train, x="tenure", bins=20, ax=axes[0, 0], color="#127872")
    axes[0, 0].set_title("Tenure distribution (months)")
    sns.boxplot(data=train, x="TotalCharges", ax=axes[0, 1], color="#65aaa0")
    axes[0, 1].set_title("Total charges boxplot")
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", center=0, vmin=-1, vmax=1,
                cmap="vlag", ax=axes[1, 0], annot_kws={"size": 9})
    axes[1, 0].set_title("Pearson correlation")
    sns.countplot(data=train, x="Churn", ax=axes[1, 1], color="#127872")
    axes[1, 1].set_title("Target distribution")
    axes[1, 1].bar_label(axes[1, 1].containers[0])
    fig.savefig(out / "eda.png", dpi=180)
    plt.close(fig)
    return measures


def evaluate(x_train, y_train, x_test, y_test, out):
    models = {
        "LR": LogisticRegression(max_iter=3000, random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=100, random_state=SEED),
    }
    results, selected, searches = [], {}, {}
    primary = ["Base", "Exp-1", "Exp-2", "Exp-3"]
    for model_name, model in models.items():
        for name, configuration in EXPERIMENTS.items():
            estimator = pipeline(configuration, model)
            scores = cross_validate(estimator, x_train, y_train, cv=CV, scoring=METRICS,
                                    return_train_score=True, n_jobs=2, error_score="raise")
            row = {
                "model": model_name, "experiment": name,
                "train_auc": scores["train_roc_auc"].mean(),
                "cv_auc_sd": scores["test_roc_auc"].std(),
            }
            row.update({f"cv_{metric}": scores[f"test_{metric}"].mean() for metric in METRICS})
            if name in primary:
                estimator.fit(x_train, y_train)
                row.update({f"test_{metric}": estimator_score(metric, estimator, x_test, y_test)
                            for metric in METRICS})
                if name in ("Exp-2", "Exp-3"):
                    prepare = estimator.named_steps["prepare"]
                    selector = estimator.named_steps["select"]
                    ranked = pd.Series(selector.scores_, index=prepare.get_feature_names_out())
                    selected[name] = ranked[selector.get_support()].sort_values(ascending=False).to_dict()
            results.append(row)

        parameter_grid = {"select__k": [10, "all"]}
        if model_name == "LR":
            parameter_grid["model__C"] = [.1, 1, 10]
        else:
            parameter_grid.update({"model__max_depth": [8, None], "model__min_samples_leaf": [1, 4]})
        search = GridSearchCV(pipeline(EXPERIMENTS["Exp-1"], model), parameter_grid, cv=CV,
                              scoring="roc_auc", n_jobs=2, error_score="raise")
        search.fit(x_train, y_train)
        searches[model_name] = {
            "cv_auc": search.best_score_, "params": search.best_params_,
            **{metric: estimator_score(metric, search, x_test, y_test) for metric in METRICS},
        }
        if model_name == "RF":
            importance_plot(search.best_estimator_, x_test, y_test, out)

    pd.DataFrame(results).to_csv(out / "scores.csv", index=False)
    return selected, searches


def estimator_score(metric, model, x, y):
    from sklearn.metrics import get_scorer
    return get_scorer(metric)(model, x, y)


def importance_plot(model, x_test, y_test, out):
    used = NUMERIC + CATEGORICAL
    scores = permutation_importance(model, x_test[used], y_test, scoring="roc_auc",
                                    n_repeats=15, random_state=SEED, n_jobs=2)
    importance = pd.DataFrame({
        "feature": used, "mean": scores.importances_mean, "sd": scores.importances_std,
    }).sort_values("mean")
    importance.to_csv(out / "importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    top = importance.tail(10)
    ax.barh(top["feature"], top["mean"], xerr=top["sd"],
            color="#127872", capsize=3)
    ax.axvline(0, color="#34495e", linewidth=1)
    ax.set_xlabel("Decrease in test ROC-AUC (mean ± SD, 15 shuffles)")
    ax.set_title("Tuned Random Forest | permutation importance")
    fig.savefig(out / "importance.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/telco-churn.csv"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.data.exists():
        args.data.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(URL, args.data)
    data = pd.read_csv(args.data)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    y = data["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Churn must contain only Yes or No.")
    x_train, x_test, y_train, y_test = train_test_split(
        data.drop(columns="Churn"), y, test_size=.2, stratify=y, random_state=SEED)
    measures = eda(x_train.assign(Churn=y_train), args.out)
    selected, searches = evaluate(x_train, y_train, x_test, y_test, args.out)
    summary = {
        "sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "shape": data.shape, "train_size": len(x_train), "test_size": len(x_test),
        "target_counts": y.value_counts().to_dict(), "train_target": y_train.value_counts().to_dict(),
        "missing_counts": data.isna().sum().to_dict(), "duplicates": int(data.duplicated().sum()),
        "eda": measures, "selected": selected, "grid_search": searches,
        "churn_by_contract": y_train.groupby(x_train["Contract"]).mean().to_dict(),
        "missing_total_with_zero_tenure": int((data["TotalCharges"].isna() & data["tenure"].eq(0)).sum()),
        "correlations": x_train[NUMERIC + ["SeniorCitizen"]].assign(Churn=y_train).corr()["Churn"].to_dict(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Data shape: {data.shape} | Train: {len(x_train)} | Test: {len(x_test)}")
    print(pd.read_csv(args.out / "scores.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
