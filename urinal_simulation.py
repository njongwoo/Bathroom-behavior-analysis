from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


N_STUDENTS = 100
N_DAYS = 20
N_URINALS = 5
DURATION = 60
SIGMAS = [15, 25, 60]
MEAN_TIME = 12.5 * 3600
NEIGHBORS = [[1], [0, 2], [1, 3], [2, 4], [3]]
FEATURES = [
    "avg_distance",
    "adjacent_avoidance_rate",
    "nearest_selection_rate",
]

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

AVAILABLE_FONTS = {font.name for font in font_manager.fontManager.ttflist}
KOREAN_FONT = next(
    (
        name
        for name in [
            "Malgun Gothic",
            "AppleGothic",
            "NanumGothic",
            "Noto Sans CJK KR",
            "Noto Sans CJK JP",
        ]
        if name in AVAILABLE_FONTS
    ),
    None,
)
if KOREAN_FONT:
    plt.rcParams["font.family"] = KOREAN_FONT
plt.rcParams["axes.unicode_minus"] = False

PREFERENCE_RNG = np.random.default_rng(42)
DISTANCE_PREF = PREFERENCE_RNG.uniform(0.2, 1.2, N_STUDENTS)
NEIGHBOR_PREF = PREFERENCE_RNG.uniform(0.4, 2.5, N_STUDENTS)
ARRIVAL_Z = np.random.default_rng(1042).standard_normal((N_DAYS, N_STUDENTS))


def simulate(sigma_min):
    choice_rng = np.random.default_rng(2042)
    records = []

    for day in range(1, N_DAYS + 1):
        arrivals = MEAN_TIME + sigma_min * 60 * ARRIVAL_Z[day - 1]
        available_at = np.zeros(N_URINALS)
        intervals = [[] for _ in range(N_URINALS)]

        for student in np.argsort(arrivals):
            arrival = float(arrivals[student])

            occupied_at_arrival = [
                int(any(start <= arrival < end for start, end in intervals[u]))
                for u in range(N_URINALS)
            ]

            start_time = max(arrival, float(available_at.min()))
            available_choices = np.flatnonzero(available_at <= start_time + 1e-9)

            adjacent_counts = np.array([
                sum(
                    available_at[neighbor] > start_time + 1e-9
                    for neighbor in NEIGHBORS[urinal]
                )
                for urinal in available_choices
            ])

            scores = (
                -DISTANCE_PREF[student] * available_choices
                -NEIGHBOR_PREF[student] * adjacent_counts
            )
            probabilities = np.exp(scores - scores.max())
            probabilities /= probabilities.sum()

            selected_position = int(
                choice_rng.choice(len(available_choices), p=probabilities)
            )
            selected_urinal = int(available_choices[selected_position])
            occupied_at_choice = int(np.sum(available_at > start_time + 1e-9))

            avoidance_opportunity = int(
                occupied_at_choice > 0 and np.any(adjacent_counts == 0)
            )
            avoided = int(
                avoidance_opportunity and adjacent_counts[selected_position] == 0
            )

            end_time = start_time + DURATION
            available_at[selected_urinal] = end_time
            intervals[selected_urinal].append((start_time, end_time))

            records.append({
                "day": day,
                "user_id": int(student + 1),
                "visit_time": arrival,
                "start_time": start_time,
                "waiting_time": start_time - arrival,
                "selected_urinal": selected_urinal + 1,
                "selected_distance": selected_urinal + 1,
                "occupied_count": int(sum(occupied_at_arrival)),
                "nearest_selection": int(
                    selected_urinal == int(available_choices.min())
                ),
                "adjacent_count": int(adjacent_counts[selected_position]),
                "avoid_opportunity": avoidance_opportunity,
                "avoided": avoided,
                "usage_duration": DURATION,
            })

    return pd.DataFrame(records)


def calculate_features(visits):
    features = visits.groupby("user_id").agg(
        avg_distance=("selected_distance", "mean"),
        nearest_selection_rate=("nearest_selection", "mean"),
        avoid_opportunities=("avoid_opportunity", "sum"),
        avoided=("avoided", "sum"),
    )

    features["adjacent_avoidance_rate"] = (
        features["avoided"]
        / features["avoid_opportunities"].replace(0, np.nan)
    )

    return features


def cluster_users(features):
    valid = features.dropna(subset=FEATURES).copy()
    standardized = StandardScaler().fit_transform(valid[FEATURES])

    silhouette_scores = {}

    for k in range(2, 6):
        labels = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=20,
        ).fit_predict(standardized)

        silhouette_scores[k] = float(
            silhouette_score(standardized, labels)
        )

    best_k = max(silhouette_scores, key=silhouette_scores.get)

    final_model = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=20,
    )
    valid["cluster"] = final_model.fit_predict(standardized)

    return valid, standardized, silhouette_scores, best_k


def save_pca(standardized, clustered, sigma_min):
    points = PCA(n_components=2).fit_transform(standardized)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(
        points[:, 0],
        points[:, 1],
        c=clustered["cluster"],
        cmap="tab10",
        s=38,
        alpha=0.85,
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"PCA - sigma {sigma_min} min")
    ax.grid(alpha=0.2)
    fig.tight_layout()

    output_path = BASE_DIR / f"IV_4_PCA_{sigma_min}분.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_silhouette_chart(summary):
    if KOREAN_FONT:
        labels = ["붐비는 날\\n15분", "보통 날\\n25분", "한산한 날\\n60분"]
        chart_title = "혼잡 조건별 K-Means 실루엣 점수"
        y_label = "실루엣 점수"
    else:
        labels = ["Busy\\n15 min", "Moderate\\n25 min", "Quiet\\n60 min"]
        chart_title = "K-Means Silhouette Scores by Scenario"
        y_label = "Silhouette score"

    values = summary["silhouette"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values)
    ax.set_title(chart_title)
    ax.set_ylabel(y_label)
    ax.set_ylim(0, max(values) * 1.25)
    ax.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )

    fig.tight_layout()
    fig.savefig(BASE_DIR / "IV_3_실루엣_점수_비교.png", dpi=200)
    plt.close(fig)


def save_congestion_chart(summary):
    if KOREAN_FONT:
        labels = ["붐비는 날\\n15분", "보통 날\\n25분", "한산한 날\\n60분"]
        occupancy_label = "3개 이상 점유 비율"
        waiting_label = "대기 발생 횟수"
        x_label = "3개 이상 점유 비율 (%)"
        y_label = "대기 발생 횟수 (건)"
        chart_title = "혼잡도와 대기 발생 비교"
        occupancy_suffix = "%"
        waiting_suffix = "건"
    else:
        labels = ["Busy\\n15 min", "Moderate\\n25 min", "Quiet\\n60 min"]
        occupancy_label = "3+ urinals occupied"
        waiting_label = "Waiting events"
        x_label = "Visits with 3+ occupied urinals (%)"
        y_label = "Waiting events"
        chart_title = "Occupancy and Waiting Comparison"
        occupancy_suffix = "%"
        waiting_suffix = ""

    x = np.arange(len(labels))
    width = 0.34

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    occupancy_bars = ax1.bar(
        x - width / 2,
        summary["occupancy_ge3_pct"],
        width,
        label=occupancy_label,
        color="#3478C8",
    )
    waiting_bars = ax2.bar(
        x + width / 2,
        summary["wait_events"],
        width,
        label=waiting_label,
        color="#D9534F",
    )

    ax1.set_xticks(x, labels)
    ax1.set_ylabel(x_label)
    ax2.set_ylabel(y_label)
    ax1.set_title(chart_title)
    ax1.grid(axis="y", alpha=0.2)

    for bar, value in zip(occupancy_bars, summary["occupancy_ge3_pct"]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}{occupancy_suffix}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    for bar, value in zip(waiting_bars, summary["wait_events"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(value)}{waiting_suffix}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right")

    fig.tight_layout()
    fig.savefig(BASE_DIR / "congestion_waiting_comparison.png", dpi=200)
    plt.close(fig)


def main():
    summary_rows = []
    silhouette_rows = []
    cluster_rows = []

    for sigma_min in SIGMAS:
        visits = simulate(sigma_min)
        features = calculate_features(visits)
        clustered, standardized, scores, best_k = cluster_users(features)

        visits.to_csv(
            OUTPUT_DIR / f"visits_{sigma_min}min.csv",
            index=False,
            encoding="utf-8-sig",
        )
        features.to_csv(
            OUTPUT_DIR / f"features_{sigma_min}min.csv",
            encoding="utf-8-sig",
        )
        clustered.to_csv(
            OUTPUT_DIR / f"clusters_{sigma_min}min.csv",
            encoding="utf-8-sig",
        )

        save_pca(standardized, clustered, sigma_min)

        summary_rows.append({
            "sigma_min": sigma_min,
            "visits": len(visits),
            "occupancy_ge3_pct": 100 * (visits["occupied_count"] >= 3).mean(),
            "wait_events": int((visits["waiting_time"] > 1e-9).sum()),
            "avg_wait_seconds": visits["waiting_time"].mean(),
            "clustered_users": len(clustered),
            "best_k": best_k,
            "silhouette": scores[best_k],
            "avg_distance": features["avg_distance"].mean(),
            "adjacent_avoidance_rate": features[
                "adjacent_avoidance_rate"
            ].mean(),
            "nearest_selection_rate": features[
                "nearest_selection_rate"
            ].mean(),
        })

        for k, score in scores.items():
            silhouette_rows.append({
                "sigma_min": sigma_min,
                "k": k,
                "silhouette": score,
            })

        for cluster_id, group in clustered.groupby("cluster"):
            cluster_rows.append({
                "sigma_min": sigma_min,
                "cluster": int(cluster_id) + 1,
                "students": len(group),
                "avg_distance": group["avg_distance"].mean(),
                "adjacent_avoidance_rate": group[
                    "adjacent_avoidance_rate"
                ].mean(),
                "nearest_selection_rate": group[
                    "nearest_selection_rate"
                ].mean(),
                "avg_avoid_opportunities": group[
                    "avoid_opportunities"
                ].mean(),
            })

        print(
            f"sigma={sigma_min} min | visits={len(visits)} | "
            f"users={len(clustered)} | K={best_k} | "
            f"silhouette={scores[best_k]:.3f}"
        )

    summary = pd.DataFrame(summary_rows)
    silhouette_table = pd.DataFrame(silhouette_rows)
    cluster_profiles = pd.DataFrame(cluster_rows)

    summary.to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    silhouette_table.to_csv(
        OUTPUT_DIR / "silhouette_scores.csv",
        index=False,
        encoding="utf-8-sig",
    )
    cluster_profiles.to_csv(
        OUTPUT_DIR / "cluster_profiles.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_silhouette_chart(summary)
    save_congestion_chart(summary)

    print("\nAll results and graphs have been saved.")
    print(f"CSV output folder: {OUTPUT_DIR}")
    print(f"Graph output folder: {BASE_DIR}")


if __name__ == "__main__":
    main()
