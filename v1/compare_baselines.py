from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MODELS_DIR = Path("results/models")
PLOTS_DIR = MODELS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR = Path("processed_data")

plt.style.use("seaborn-v0_8-whitegrid")

EXPECTED_METRIC_FILES = [
    "metrics_lightgbm.csv",
    "metrics_xgboost.csv",
    "metrics_random_forest.csv",
    "metrics_arima.csv",
    "metrics_gru_fpga.csv",
]


def load_clean_metrics() -> pd.DataFrame:
    frames = []
    for fname in EXPECTED_METRIC_FILES:
        fpath = MODELS_DIR / fname
        if fpath.exists():
            frames.append(pd.read_csv(fpath))
        else:
            print(f"Warning: {fpath} not found, skipping.")

    if not frames:
        raise FileNotFoundError(f"None of {EXPECTED_METRIC_FILES} found in {MODELS_DIR}")

    combined = pd.concat(frames, ignore_index=True)

    # Strip whitespace and remove summary rows or legacy SR rows
    combined["Model"] = combined["Model"].astype(str).str.strip()
    combined["Target"] = combined["Target"].astype(str).str.strip()
    combined = combined[
        (~combined["Target"].str.upper().str.startswith("MEAN_"))
        & (~combined["Target"].str.upper().eq("MEAN_ALL_FEATURES"))
        & (~combined["Target"].str.lower().str.startswith("sr"))
    ].copy()

    # Keep only targets present across ALL loaded models so averages are 100% apples-to-apples
    n_models = combined["Model"].nunique()
    target_counts = combined.groupby("Target")["Model"].nunique()
    common_targets = target_counts[target_counts == n_models].index
    combined = combined[combined["Target"].isin(common_targets)].copy()

    combined = combined.drop_duplicates(subset=["Model", "Target"], keep="last").reset_index(drop=True)

    if "Accuracy" not in combined.columns:
        combined["Accuracy"] = np.nan
    if "MAPE" in combined.columns:
        missing_acc = combined["Accuracy"].isna() & combined["MAPE"].notna()
        combined.loc[missing_acc, "Accuracy"] = np.maximum(0.0, 100.0 - combined.loc[missing_acc, "MAPE"]).round(4)

    return combined


def plot_overall_summary(summary: pd.DataFrame, available_metrics: list[str]):
    metrics_to_plot = [m for m in ["R2", "Accuracy", "RMSE", "MAE"] if m in available_metrics]
    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(4.8 * len(metrics_to_plot), 4.5))
    if len(metrics_to_plot) == 1:
        axes = [axes]

    colors = plt.cm.Set2(np.linspace(0, 1, len(summary)))

    for ax, metric in zip(axes, metrics_to_plot):
        bars = ax.bar(summary["Model"], summary[metric], color=colors, edgecolor="black", linewidth=0.7)
        ax.set_title(f"Average {metric}", fontsize=12, fontweight="bold")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=18)

        for bar in bars:
            val = bar.get_height()
            if pd.notna(val):
                ax.annotate(
                    f"{val:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, val),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )

    plt.suptitle("Overall Model Comparison (Including GRU FPGA)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_overall_summary.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_per_target_heatmaps(combined: pd.DataFrame, available_metrics: list[str]):
    heatmap_metrics = [m for m in ["R2", "Accuracy", "RMSE"] if m in available_metrics]
    fig, axes = plt.subplots(
        1,
        len(heatmap_metrics),
        figsize=(6.8 * len(heatmap_metrics), max(5, 0.55 * combined["Target"].nunique())),
    )
    if len(heatmap_metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, heatmap_metrics):
        pivot = combined.pivot_table(index="Target", columns="Model", values=metric, aggfunc="mean")
        cmap = "YlGnBu" if metric in ["R2", "Accuracy"] else "YlOrRd"
        im = ax.imshow(pivot.to_numpy(), cmap=cmap, aspect="auto")

        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=20, ha="right", fontweight="bold")
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=9)
        ax.set_title(f"{metric} by Target & Model", fontsize=12, fontweight="bold")

        data_vals = pivot.to_numpy()
        mid_val = np.nanmean(data_vals)
        for i in range(data_vals.shape[0]):
            for j in range(data_vals.shape[1]):
                val = data_vals[i, j]
                if pd.notna(val):
                    text_color = "white" if val > mid_val else "black"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8.5, fontweight="bold")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_per_target_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_grouped_by_target(combined: pd.DataFrame, metric: str = "Accuracy"):
    if metric not in combined.columns:
        metric = "R2"

    pivot = combined.pivot_table(index="Target", columns="Model", values=metric, aggfunc="mean")
    ax = pivot.plot(kind="bar", figsize=(max(10, 0.9 * len(pivot)), 5.5), width=0.8, edgecolor="black", linewidth=0.5)
    ax.set_title(f"Model Comparison per Target ({metric})", fontsize=13, fontweight="bold")
    ax.set_ylabel(metric)
    ax.set_xlabel("Target Feature")
    ax.legend(title="Model", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"03_grouped_{metric.lower()}_by_target.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_timeseries_predictions(n_steps: int = 192):
    y_test_path = PROCESSED_DIR / "velachery_Y_test.csv"
    pred_files = sorted(MODELS_DIR.glob("preds_*.csv"))

    if not y_test_path.exists() or not pred_files:
        print("Skipping time-series overlay plot (velachery_Y_test.csv or preds_*.csv not found).")
        return

    y_test = pd.read_csv(y_test_path, index_col=0, parse_dates=True)
    preds = {}
    for pf in pred_files:
        model_name = pf.stem.replace("preds_", "").replace("_", " ").title()
        preds[model_name] = pd.read_csv(pf, index_col=0, parse_dates=True)

    targets_to_plot = list(y_test.columns[:4])
    fig, axes = plt.subplots(len(targets_to_plot), 1, figsize=(13, 3.2 * len(targets_to_plot)), sharex=True)
    if len(targets_to_plot) == 1:
        axes = [axes]

    y_slice = y_test.iloc[-n_steps:]

    for ax, target in zip(axes, targets_to_plot):
        ax.plot(y_slice.index, y_slice[target], label="Actual", color="black", linewidth=1.8, alpha=0.85)
        for model_name, pred_df in preds.items():
            if target in pred_df.columns:
                common = y_slice.index.intersection(pred_df.index)
                ax.plot(common, pred_df.loc[common, target], label=model_name, linewidth=1.3, linestyle="--", alpha=0.85)

        ax.set_ylabel(target, fontsize=9, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5, ncol=min(len(preds) + 1, 4))

    axes[0].set_title(f"Actual vs. Predicted Time-Series (Last {n_steps} Intervals / ~48 Hours)", fontsize=13, fontweight="bold")
    axes[-1].set_xlabel("Timestamp")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_actual_vs_predicted_timeseries.png", dpi=300, bbox_inches="tight")
    plt.close()


def compare_all():
    combined = load_clean_metrics()
    combined.to_csv(MODELS_DIR / "all_models_per_target.csv", index=False)

    candidate_metrics = ["MAE", "MSE", "RMSE", "R2", "MAPE", "Accuracy"]
    available_metrics = [m for m in candidate_metrics if m in combined.columns]

    summary = (
        combined.groupby("Model", as_index=False)[available_metrics]
        .mean(numeric_only=True)
        .round(4)
    )
    print("=== OVERALL MODEL COMPARISON (INCLUDING GRU FPGA) ===")
    print(summary.to_string(index=False))
    summary.to_csv(MODELS_DIR / "all_models_summary.csv", index=False)

    plot_overall_summary(summary, available_metrics)
    plot_per_target_heatmaps(combined, available_metrics)
    plot_grouped_by_target(combined, metric="Accuracy" if "Accuracy" in available_metrics else "R2")
    plot_timeseries_predictions(n_steps=192)

    print(f"\nComparison plots saved successfully in: {PLOTS_DIR.resolve()}")


if __name__ == "__main__":
    compare_all()