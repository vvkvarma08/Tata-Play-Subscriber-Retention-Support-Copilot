"""Part C Tasks 3-4: Collinearity, Ridge & Lasso spend models, stability, and revenue at risk."""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

COLLINEAR_COLS = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

ALPHA_GRID = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def run_revenue_and_risk(clean_dir: str = "data/clean", output_dir: str = "outputs") -> dict:
    """Analyze collinearity, train/tune spend models, run stability test, and build priority list."""
    os.makedirs(output_dir, exist_ok=True)
    subs = pd.read_csv(f"{clean_dir}/subscribers.csv")

    # Task 3(a): Correlation matrix
    corr_matrix = subs[COLLINEAR_COLS].corr()
    high_corr_pairs = []
    for i in range(len(COLLINEAR_COLS)):
        for j in range(i + 1, len(COLLINEAR_COLS)):
            c1, c2 = COLLINEAR_COLS[i], COLLINEAR_COLS[j]
            r_val = float(corr_matrix.loc[c1, c2])
            if abs(r_val) > 0.9:
                high_corr_pairs.append({"pair": f"{c1} - {c2}", "r": round(r_val, 3)})

    # Task 3(b): Spend prediction on active subscribers (churned == 0)
    active = subs[subs["churned"] == 0].copy()
    X = active[SPEND_FEATURES]
    y = active["next_cycle_recharge_inr"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    lin_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    lin_cv_r2 = float(cross_val_score(lin_pipe, X_train, y_train, cv=5, scoring="r2").mean())
    lin_pipe.fit(X_train, y_train)
    lin_pred = lin_pipe.predict(X_test)

    ridge_grid = GridSearchCV(
        estimator=Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
        param_grid={"model__alpha": ALPHA_GRID},
        cv=5,
        scoring="r2",
    )
    ridge_grid.fit(X_train, y_train)
    best_ridge = ridge_grid.best_estimator_
    ridge_pred = best_ridge.predict(X_test)

    lasso_grid = GridSearchCV(
        estimator=Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))]),
        param_grid={"model__alpha": ALPHA_GRID},
        cv=5,
        scoring="r2",
    )
    lasso_grid.fit(X_train, y_train)
    best_lasso = lasso_grid.best_estimator_
    lasso_pred = best_lasso.predict(X_test)

    def eval_reg(y_true, y_hat):
        return {
            "test_r2": round(float(r2_score(y_true, y_hat)), 4),
            "test_mae": round(float(mean_absolute_error(y_true, y_hat)), 2),
            "test_rmse": round(float(root_mean_squared_error(y_true, y_hat)), 2),
        }

    # Task 3(c): Lasso coefficients (identify exact zeros)
    lasso_coefs = dict(zip(SPEND_FEATURES, best_lasso.named_steps["model"].coef_))
    lasso_zero_features = [f for f, c in lasso_coefs.items() if float(c) == 0.0]

    # Task 3(d): Coefficient stability experiment across five 80% subsamples
    lin_hours_coefs = []
    ridge30_hours_coefs = []
    hours_idx = SPEND_FEATURES.index("hours_watched_per_week")

    for k in range(5):
        X_sub = X_train.sample(frac=0.8, random_state=k)
        y_sub = y_train.loc[X_sub.index]

        lp = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
        lp.fit(X_sub, y_sub)
        lin_hours_coefs.append(float(lp.named_steps["model"].coef_[hours_idx]))

        rp = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))])
        rp.fit(X_sub, y_sub)
        ridge30_hours_coefs.append(float(rp.named_steps["model"].coef_[hours_idx]))

    stability = {
        "linear_regression_coefs": [round(c, 4) for c in lin_hours_coefs],
        "ridge_alpha30_coefs": [round(c, 4) for c in ridge30_hours_coefs],
        "linear_std_ddof0": round(float(np.std(lin_hours_coefs, ddof=0)), 4),
        "ridge_std_ddof0": round(float(np.std(ridge30_hours_coefs, ddof=0)), 4),
        "linear_std_ddof1": round(float(np.std(lin_hours_coefs, ddof=1)), 4),
        "ridge_std_ddof1": round(float(np.std(ridge30_hours_coefs, ddof=1)), 4),
    }

    # Task 4: Revenue at risk on the 480 test subscribers of Part B
    test_scores = pd.read_csv(f"{output_dir}/test_scores.csv")
    segments = pd.read_csv(f"{output_dir}/segments.csv")

    test_merged = (
        test_scores.merge(subs[["subscriber_id"] + SPEND_FEATURES], on="subscriber_id", how="left")
        .merge(segments[["subscriber_id", "segment_name"]], on="subscriber_id", how="left")
    )

    predicted_next = best_ridge.predict(test_merged[SPEND_FEATURES])
    test_merged["predicted_next_recharge_inr"] = np.round(predicted_next, 2)
    test_merged["revenue_at_risk_inr"] = np.round(
        test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"], 2
    )

    priority_top15 = (
        test_merged.sort_values("revenue_at_risk_inr", ascending=False)
        .head(15)[
            [
                "subscriber_id",
                "churn_probability",
                "predicted_next_recharge_inr",
                "revenue_at_risk_inr",
                "segment_name",
                "churned",
            ]
        ]
        .reset_index(drop=True)
    )
    priority_top15.to_csv(f"{output_dir}/retention_priority.csv", index=False)

    return {
        "correlation_matrix": corr_matrix.round(3).to_dict(),
        "pairs_above_0_9": high_corr_pairs,
        "split_sizes": {"train": int(len(X_train)), "test": int(len(X_test))},
        "models": {
            "linear_regression": {"cv_r2": round(lin_cv_r2, 4), **eval_reg(y_test, lin_pred)},
            "ridge": {
                "best_alpha": float(ridge_grid.best_params_["model__alpha"]),
                "cv_r2": round(float(ridge_grid.best_score_), 4),
                **eval_reg(y_test, ridge_pred),
            },
            "lasso": {
                "best_alpha": float(lasso_grid.best_params_["model__alpha"]),
                "cv_r2": round(float(lasso_grid.best_score_), 4),
                **eval_reg(y_test, lasso_pred),
            },
        },
        "lasso_coefficients": {k: round(float(v), 4) for k, v in lasso_coefs.items()},
        "lasso_zero_features": lasso_zero_features,
        "stability_experiment": stability,
        "priority_top15_summary": {
            "total_revenue_at_risk_inr": round(float(priority_top15["revenue_at_risk_inr"].sum()), 2),
            "actual_churned_count": int(priority_top15["churned"].sum()),
            "rows": priority_top15.to_dict(orient="records"),
        },
    }
