"""Part C Tasks 1-2: K-Means subscriber segmentation, profiling, and manual assignment."""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]


def name_clusters(profile_df: pd.DataFrame) -> dict[int, str]:
    """Assign meaningful business names based on actual cluster profiles (never hardcoded IDs)."""
    names = {}
    remaining = set(profile_df["segment_id"].tolist())

    # Highest mean monthly recharge -> Premium
    premium_id = int(profile_df.loc[profile_df["mean_monthly_recharge_inr"].idxmax(), "segment_id"])
    names[premium_id] = "Premium"
    remaining.discard(premium_id)

    # Highest churn rate among remaining -> At-Risk
    rem_df = profile_df[profile_df["segment_id"].isin(remaining)]
    at_risk_id = int(rem_df.loc[rem_df["churn_rate"].idxmax(), "segment_id"])
    names[at_risk_id] = "At-Risk"
    remaining.discard(at_risk_id)

    # Remaining clusters sorted by mean_hours_watched_per_week descending
    rem_sorted = profile_df[profile_df["segment_id"].isin(remaining)].sort_values(
        "mean_hours_watched_per_week", ascending=False
    )
    fallback_labels = ["Loyal Family", "Budget", "Standard"]
    for idx, (_, row) in enumerate(rem_sorted.iterrows()):
        names[int(row["segment_id"])] = fallback_labels[idx]

    return names


def run_segmentation(
    clean_dir: str = "data/clean",
    output_dir: str = "outputs",
    chosen_k: int = 4,
) -> dict:
    """Run K=2..8 sweep, fit chosen K, profile segments, assign new subscriber, save segments.csv."""
    os.makedirs(output_dir, exist_ok=True)
    subs = pd.read_csv(f"{clean_dir}/subscribers.csv")

    X = subs[CLUSTER_FEATURES].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Task 1: Sweep K from 2 to 8
    k_sweep = []
    models_by_k = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        k_sweep.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(sil, 4),
            }
        )
        models_by_k[k] = (km, labels)

    # Task 2: Profile chosen K
    final_km, final_labels = models_by_k[chosen_k]
    work = subs[["subscriber_id", "churned"] + CLUSTER_FEATURES].copy()
    work["segment_id"] = final_labels

    profile = (
        work.groupby("segment_id", as_index=False)
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure_months=("tenure_months", "mean"),
            mean_hours_watched_per_week=("hours_watched_per_week", "mean"),
            mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
    )

    name_map = name_clusters(profile)
    profile["segment_name"] = profile["segment_id"].map(name_map)
    work["segment_name"] = work["segment_id"].map(name_map)

    # Save outputs/segments.csv
    segments_out = work[["subscriber_id", "segment_id", "segment_name"]].copy()
    segments_out.to_csv(f"{output_dir}/segments.csv", index=False)

    # Hand assignment for new subscriber: (tenure=4, hours=15, monthly_recharge=520)
    new_sub = pd.DataFrame(
        [[4, 15.0, 520.0]],
        columns=CLUSTER_FEATURES,
    )
    new_sub_scaled = scaler.transform(new_sub)[0]
    distances = {}
    for cid, centroid in enumerate(final_km.cluster_centers_):
        dist = float(np.linalg.norm(new_sub_scaled - centroid))
        distances[int(cid)] = {
            "segment_name": name_map[int(cid)],
            "distance": round(dist, 4),
        }

    manual_cid = min(distances, key=lambda c: distances[c]["distance"])
    predict_cid = int(final_km.predict(new_sub_scaled.reshape(1, -1))[0])
    assert manual_cid == predict_cid, "Manual centroid assignment disagrees with kmeans.predict!"

    profile_records = []
    for _, row in profile.sort_values("segment_id").iterrows():
        profile_records.append(
            {
                "segment_id": int(row["segment_id"]),
                "segment_name": row["segment_name"],
                "size": int(row["size"]),
                "mean_tenure_months": round(float(row["mean_tenure_months"]), 2),
                "mean_hours_watched_per_week": round(float(row["mean_hours_watched_per_week"]), 2),
                "mean_monthly_recharge_inr": round(float(row["mean_monthly_recharge_inr"]), 2),
                "churn_rate_pct": round(float(row["churn_rate"] * 100.0), 2),
            }
        )

    return {
        "k_sweep": k_sweep,
        "chosen_k": chosen_k,
        "profiles": profile_records,
        "new_subscriber_assignment": {
            "raw_features": {"tenure_months": 4, "hours_watched_per_week": 15, "monthly_recharge_inr": 520},
            "scaled_features": [round(float(v), 4) for v in new_sub_scaled],
            "centroid_distances": distances,
            "manual_segment_id": manual_cid,
            "manual_segment_name": name_map[manual_cid],
            "kmeans_predict_segment_id": predict_cid,
            "agrees_with_predict": manual_cid == predict_cid,
        },
    }
