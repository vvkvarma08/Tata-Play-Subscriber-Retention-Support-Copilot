"""Part B: Churn prediction pipeline, leakage audit, CV tuning, cost-based thresholding."""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import ALL_FEATURES, CATEGORICAL_FEATURES, LEAKAGE_COLUMNS, NUMERIC_FEATURES, build_subscriber_features

MISSED_CHURN_COST_INR = 1200
NEEDLESS_OFFER_COST_INR = 300


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Create the leak-free preprocessing ColumnTransformer."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )


def compute_metrics_at_threshold(y_true: pd.Series, probs: np.ndarray, threshold: float) -> dict:
    """Compute confusion matrix counts, classification metrics, and business cost."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    total_cost = int(MISSED_CHURN_COST_INR * fn + NEEDLESS_OFFER_COST_INR * fp)
    return {
        "threshold": round(float(threshold), 2),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "cost_inr": total_cost,
    }


def run_part_b(clean_dir: str = "data/clean", output_dir: str = "outputs") -> dict:
    """Run all Part B tasks and save churn_model.joblib and test_scores.csv."""
    os.makedirs(output_dir, exist_ok=True)
    subs = pd.read_csv(f"{clean_dir}/subscribers.csv")
    rech = pd.read_csv(f"{clean_dir}/recharges.csv")

    df = build_subscriber_features(subs, rech)
    missing_recency = int(df["recency_days"].isna().sum())

    y = df["churned"].astype(int)
    X_all_cols = df[ALL_FEATURES + LEAKAGE_COLUMNS]

    # Task 2(b): Three-way stratified split (60% train, 20% validation, 20% test)
    X_temp_full, X_test_full, y_temp, y_test, id_temp, id_test = train_test_split(
        X_all_cols,
        y,
        df["subscriber_id"],
        test_size=0.2,
        stratify=y,
        random_state=42,
    )
    X_train_full, X_val_full, y_train, y_val = train_test_split(
        X_temp_full,
        y_temp,
        test_size=0.25,
        stratify=y_temp,
        random_state=42,
    )

    X_train = X_train_full[ALL_FEATURES].copy()
    X_val = X_val_full[ALL_FEATURES].copy()
    X_test = X_test_full[ALL_FEATURES].copy()

    # Task 2(c): Leakage experiment on validation set
    leaky_pre = build_preprocessor(
        NUMERIC_FEATURES + ["next_cycle_recharge_inr"],
        CATEGORICAL_FEATURES + ["closure_request_logged"],
    )
    leaky_rf = Pipeline(
        steps=[
            ("preprocessor", leaky_pre),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    leaky_rf.fit(X_train_full, y_train)
    leaky_val_preds = leaky_rf.predict(X_val_full)

    clean_pre_exp = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    clean_rf_exp = Pipeline(
        steps=[
            ("preprocessor", clean_pre_exp),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    clean_rf_exp.fit(X_train, y_train)
    clean_val_preds = clean_rf_exp.predict(X_val)

    leakage_experiment = {
        "with_leakage_val_accuracy": float(accuracy_score(y_val, leaky_val_preds)),
        "with_leakage_val_f1": float(f1_score(y_val, leaky_val_preds)),
        "without_leakage_val_accuracy": float(accuracy_score(y_val, clean_val_preds)),
        "without_leakage_val_f1": float(f1_score(y_val, clean_val_preds)),
    }

    # Task 3: Preprocessing inspection (fit ONLY on training rows)
    preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_val_transformed = preprocessor.transform(X_val)
    X_test_transformed = preprocessor.transform(X_test)

    # Confirm zero missing values after transformation
    assert int(np.isnan(X_train_transformed).sum()) == 0
    assert int(np.isnan(X_val_transformed).sum()) == 0
    assert int(np.isnan(X_test_transformed).sum()) == 0

    num_pipe = preprocessor.named_transformers_["num"]
    age_idx = NUMERIC_FEATURES.index("age")
    tenure_idx = NUMERIC_FEATURES.index("tenure_months")
    learned_median_age = float(num_pipe.named_steps["imputer"].statistics_[age_idx])
    learned_mean_tenure = float(num_pipe.named_steps["scaler"].mean_[tenure_idx])
    full_mean_tenure = float(df["tenure_months"].mean())

    preprocessing_info = {
        "output_columns": int(X_train_transformed.shape[1]),
        "learned_median_age": learned_median_age,
        "train_scaler_mean_tenure": round(learned_mean_tenure, 2),
        "full_data_mean_tenure": round(full_mean_tenure, 2),
        "nulls_after_transform": 0,
    }

    # Task 4: Baseline, simple models, and overfitting sweep
    majority_preds = np.zeros(len(y_val), dtype=int)
    majority_baseline = {
        "val_accuracy": float(accuracy_score(y_val, majority_preds)),
        "val_f1": float(f1_score(y_val, majority_preds, zero_division=0)),
    }

    lr_base = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    lr_base.fit(X_train, y_train)
    lr_val_preds = lr_base.predict(X_val)
    lr_baseline = {
        "val_accuracy": float(accuracy_score(y_val, lr_val_preds)),
        "val_precision": float(precision_score(y_val, lr_val_preds)),
        "val_recall": float(recall_score(y_val, lr_val_preds)),
        "val_f1": float(f1_score(y_val, lr_val_preds)),
    }

    dt_unrestricted = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("classifier", DecisionTreeClassifier(random_state=42)),
        ]
    )
    dt_unrestricted.fit(X_train, y_train)
    unrestricted_dt_stats = {
        "train_accuracy": float(accuracy_score(y_train, dt_unrestricted.predict(X_train))),
        "val_f1": float(f1_score(y_val, dt_unrestricted.predict(X_val))),
    }
    default_rf_stats = {
        "train_accuracy": float(accuracy_score(y_train, clean_rf_exp.predict(X_train))),
        "val_f1": float(f1_score(y_val, clean_val_preds)),
    }

    depth_sweep = []
    for depth in range(1, 11):
        dt_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("classifier", DecisionTreeClassifier(max_depth=depth, random_state=42)),
            ]
        )
        dt_pipe.fit(X_train, y_train)
        depth_sweep.append(
            {
                "max_depth": depth,
                "train_accuracy": float(accuracy_score(y_train, dt_pipe.predict(X_train))),
                "val_f1": float(f1_score(y_val, dt_pipe.predict(X_val))),
            }
        )

    # Task 5: Tune with 5-fold Stratified CV on training rows only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        estimator=Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        ),
        param_grid={"classifier__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)

    rf_grid = GridSearchCV(
        estimator=Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("classifier", RandomForestClassifier(random_state=42)),
            ]
        ),
        param_grid={
            "classifier__n_estimators": [50, 100, 150],
            "classifier__max_depth": [3, 4, 5, 6, 8],
            "classifier__max_features": [3, 4, 5],
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)

    cv_summary = {
        "lr": {
            "combinations": 5,
            "fits": 25,
            "best_params": lr_grid.best_params_,
            "best_cv_f1_mean": float(lr_grid.best_score_),
            "best_cv_f1_std": float(lr_grid.cv_results_["std_test_score"][lr_grid.best_index_]),
            "all_c_scores": {
                str(p["classifier__C"]): round(float(m), 4)
                for p, m in zip(lr_grid.cv_results_["params"], lr_grid.cv_results_["mean_test_score"])
            },
        },
        "rf": {
            "combinations": 45,
            "fits": 225,
            "best_params": rf_grid.best_params_,
            "best_cv_f1_mean": float(rf_grid.best_score_),
            "best_cv_f1_std": float(rf_grid.cv_results_["std_test_score"][rf_grid.best_index_]),
        },
    }

    # Task 6: Cost-based threshold selection on validation set, then one-time test evaluation
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    best_lr = lr_grid.best_estimator_
    best_rf = rf_grid.best_estimator_

    lr_val_probs = best_lr.predict_proba(X_val)[:, 1]
    rf_val_probs = best_rf.predict_proba(X_val)[:, 1]

    lr_val_curve = [compute_metrics_at_threshold(y_val, lr_val_probs, t) for t in thresholds]
    rf_val_curve = [compute_metrics_at_threshold(y_val, rf_val_probs, t) for t in thresholds]

    lr_best_val = min(lr_val_curve, key=lambda r: (r["cost_inr"], r["threshold"]))
    rf_best_val = min(rf_val_curve, key=lambda r: (r["cost_inr"], r["threshold"]))

    # Select model purely from validation cost
    if rf_best_val["cost_inr"] <= lr_best_val["cost_inr"]:
        selected_name = "Random Forest"
        selected_model = best_rf
        selected_threshold = rf_best_val["threshold"]
    else:
        selected_name = "Logistic Regression"
        selected_model = best_lr
        selected_threshold = lr_best_val["threshold"]

    # Evaluate both tuned models on untouched test set once
    lr_test_probs = best_lr.predict_proba(X_test)[:, 1]
    rf_test_probs = best_rf.predict_proba(X_test)[:, 1]
    lr_test_metrics = compute_metrics_at_threshold(y_test, lr_test_probs, lr_best_val["threshold"])
    rf_test_metrics = compute_metrics_at_threshold(y_test, rf_test_probs, rf_best_val["threshold"])

    test_churners = int(y_test.sum())
    test_non_churners = int((1 - y_test).sum())
    no_action_cost = MISSED_CHURN_COST_INR * test_churners
    offer_all_cost = NEEDLESS_OFFER_COST_INR * test_non_churners

    # Task 7: Explainability, persistence, and test_scores.csv
    rf_feature_names = best_rf.named_steps["preprocessor"].get_feature_names_out()
    rf_importances = best_rf.named_steps["classifier"].feature_importances_
    top5_rf = sorted(
        zip(rf_feature_names, rf_importances),
        key=lambda x: x[1],
        reverse=True,
    )[:5]

    lr_feature_names = best_lr.named_steps["preprocessor"].get_feature_names_out()
    lr_coefs = best_lr.named_steps["classifier"].coef_[0]
    lr_coef_map = {name: float(coef) for name, coef in zip(lr_feature_names, lr_coefs)}

    model_path = f"{output_dir}/churn_model.joblib"
    joblib.dump(selected_model, model_path)
    reloaded_model = joblib.load(model_path)

    selected_test_probs = selected_model.predict_proba(X_test)[:, 1]
    reloaded_test_probs = reloaded_model.predict_proba(X_test)[:, 1]
    assert np.array_equal(selected_test_probs, reloaded_test_probs), "Reloaded model predictions mismatch!"

    test_scores = pd.DataFrame(
        {
            "subscriber_id": id_test.values,
            "churn_probability": np.round(selected_test_probs, 6),
            "churned": y_test.values,
        }
    )
    test_scores.to_csv(f"{output_dir}/test_scores.csv", index=False)

    return {
        "class_balance": {"churned": int(y.sum()), "total": int(len(y)), "pct": round(float(y.mean() * 100), 2)},
        "missing_recency_days": missing_recency,
        "split_sizes": {
            "train": {"rows": int(len(y_train)), "churners": int(y_train.sum())},
            "val": {"rows": int(len(y_val)), "churners": int(y_val.sum())},
            "test": {"rows": int(len(y_test)), "churners": int(y_test.sum())},
        },
        "leakage_experiment": leakage_experiment,
        "preprocessing_info": preprocessing_info,
        "majority_baseline": majority_baseline,
        "lr_baseline": lr_baseline,
        "unrestricted_dt": unrestricted_dt_stats,
        "default_rf": default_rf_stats,
        "depth_sweep": depth_sweep,
        "cv_summary": cv_summary,
        "validation_threshold_choice": {"lr": lr_best_val, "rf": rf_best_val},
        "selected_model_name": selected_name,
        "selected_threshold": selected_threshold,
        "test_evaluation": {
            "lr": lr_test_metrics,
            "rf": rf_test_metrics,
            "no_action_cost_inr": int(no_action_cost),
            "offer_everyone_cost_inr": int(offer_all_cost),
        },
        "top5_rf_features": [(name, round(float(imp), 4)) for name, imp in top5_rf],
        "lr_key_coefs": {
            "num__support_calls_90d": round(lr_coef_map["num__support_calls_90d"], 4),
            "num__tenure_months": round(lr_coef_map["num__tenure_months"], 4),
            "num__n_failed_6m": round(lr_coef_map["num__n_failed_6m"], 4),
            "cat__auto_renew_No": round(lr_coef_map["cat__auto_renew_No"], 4),
        },
        "joblib_reloaded_exact_match": True,
    }
