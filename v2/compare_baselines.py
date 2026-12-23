
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MODELS_DIR = Path("results/models")
PLOTS_DIR = MODELS_DIR / "plots"
PROCESSED_DIR = Path("processed_data")

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

METRICS = ["MAE", "MSE", "RMSE", "R2", "MAPE", "Accuracy"]

BASELINE_MODELS = [
    "ARIMA",
    "LightGBM",
    "XGBoost",
    "Random Forest",
    "GRU 8-step"
]

GRU_HORIZONS = [
    "GRU 8-step",
    "GRU 1-hour",
    "GRU 2-hour",
    "GRU 3-hour",
    "GRU 6-hour",
    "GRU 12-hour",
    "GRU 24-hour"
]


# ============================================================
# 1. LOAD AND CLEAN ALL METRIC FILES
# ============================================================


def identify_model(model_name, filename="", horizon=None):

    name = str(model_name).strip().lower()
    file_name = str(filename).strip().lower()

    # Baseline models
    if "arima" in name or "arima" in file_name:
        return "ARIMA"

    if "lightgbm" in name or "lightgbm" in file_name or "lgbm" in name:
        return "LightGBM"

    if "xgboost" in name or "xgboost" in file_name:
        return "XGBoost"

    if "random_forest" in name or "random_forest" in file_name:
        return "Random Forest"

    # GRU models: identify individual rows, not the entire file
    if "gru" in name or "gru" in file_name:

        # Standalone 8-step GRU
        if re.search(r"8[_ -]?step", name):
            return "GRU 8-step"

        # Use the Horizon column first
        h = str(horizon).strip().lower() if pd.notna(horizon) else ""

        # Fallback: extract horizon from Model name
        if not h or h == "nan":
            match = re.search(
                r"(1|2|3|6|8|12|24)[_ -]?(h|hr|hour)",
                name
            )

            if match:
                h = match.group(1) + "h"

        # Normalize horizon labels
        h = h.replace("_", "").replace("-", "").replace(" ", "")
        h = h.replace("hour", "h").replace("hr", "h")

        horizon_mapping = {
            "1h": "GRU 1-hour",
            "2h": "GRU 2-hour",
            "3h": "GRU 3-hour",
            "6h": "GRU 6-hour",
            "8h": "GRU 8-hour",
            "12h": "GRU 12-hour",
            "24h": "GRU 24-hour"
        }

        return horizon_mapping.get(h)

    return None



def load_clean_metrics():

    metric_files = sorted(
        MODELS_DIR.glob("metrics_*.csv")
    )

    if not metric_files:
        raise FileNotFoundError(
            f"No metrics_*.csv files found in {MODELS_DIR}"
        )

    frames = []

    for file in metric_files:

        df = pd.read_csv(file)

        df.columns = df.columns.str.strip()

        if "Model" not in df.columns or "Target" not in df.columns:
            print(f"Skipping invalid metric file: {file.name}")
            continue

        df["SourceFile"] = file.stem

        df["Model"] = df["Model"].astype(str).str.strip()
        df["Target"] = df["Target"].astype(str).str.strip()

        df["Model"] = df.apply(
            lambda row: identify_model(
                model_name=row["Model"],
                filename=row["SourceFile"],
                horizon=row.get("Horizon", None)
            ),
            axis=1
        )

        df = df[df["Model"].notna()].copy()

        frames.append(df)

    if not frames:
        raise ValueError("No recognized model metric files found.")

    combined = pd.concat(
        frames,
        ignore_index=True
    )

    # Remove summary rows and legacy SR rows
    combined = combined[
        (~combined["Target"].str.upper().str.startswith("MEAN_"))
        & (~combined["Target"].str.upper().eq("MEAN_ALL_FEATURES"))
        & (~combined["Target"].str.lower().str.startswith("sr"))
    ].copy()

    # Ensure all metric columns exist
    for metric in METRICS:

        if metric not in combined.columns:
            combined[metric] = np.nan

        combined[metric] = pd.to_numeric(
            combined[metric],
            errors="coerce"
        )

    # Derive Accuracy when missing
    missing_acc = (
        combined["Accuracy"].isna()
        & combined["MAPE"].notna()
    )

    combined.loc[missing_acc, "Accuracy"] = (
        100 - combined.loc[missing_acc, "MAPE"]
    ).clip(lower=0, upper=100)

    # Remove duplicate model-target combinations
    combined = combined.drop_duplicates(
        subset=["Model", "Target"],
        keep="last"
    ).reset_index(drop=True)

    return combined


# ============================================================
# 2. PREPARE EACH COMPARISON INDEPENDENTLY
# ============================================================

def prepare_comparison(combined, selected_models, comparison_name):

    available = [
        model for model in selected_models
        if model in combined["Model"].unique()
    ]

    missing = [
        model for model in selected_models
        if model not in available
    ]

    print(f"\n{comparison_name}")

    print("Available models:", available)

    if missing:
        print("Missing models:", missing)

    if not available:
        print("No models available for this comparison.")
        return pd.DataFrame()

    data = combined[
        combined["Model"].isin(available)
    ].copy()

    # Keep only targets common to the available models
    target_counts = (
        data.groupby("Target")["Model"].nunique()
    )

    common_targets = target_counts[
        target_counts == len(available)
    ].index

    data = data[
        data["Target"].isin(common_targets)
    ].copy()

    if data.empty:
        print("No common targets found.")
        return data

    # Preserve intended model order
    data["Model"] = pd.Categorical(
        data["Model"],
        categories=available,
        ordered=True
    )

    data = data.sort_values(
        ["Target", "Model"]
    ).reset_index(drop=True)

    print("Common targets:", len(common_targets))

    return data


# ============================================================
# 3. GENERATE SUMMARY AND PER-TARGET CSV FILES
# ============================================================

def save_comparison(data, output_prefix, comparison_title):

    if data.empty:
        return None

    available_metrics = [
        m for m in METRICS
        if data[m].notna().any()
    ]

    per_target_path = (
        MODELS_DIR / f"{output_prefix}_per_target.csv"
    )

    data.to_csv(
        per_target_path,
        index=False
    )

    
    # Overall average metrics for each model
    summary = (
        data.groupby("Model", observed=True)[available_metrics]
        .mean()
        .reindex(data["Model"].cat.categories)
        .dropna(how="all")
        .rename_axis("Model")
        .reset_index()
        .round(4)
    )


    summary_path = (
        MODELS_DIR / f"{output_prefix}_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print(f"\n=== {comparison_title} ===")
    print(summary.to_string(index=False))

    # Per-target metric comparison
    for metric in available_metrics:

        pivot = data.pivot_table(
            index="Target",
            columns="Model",
            values=metric,
            observed=False
        )

        pivot.to_csv(
            MODELS_DIR /
            f"{output_prefix}_{metric.lower()}_by_target.csv"
        )

    return summary, available_metrics


# ============================================================
# 4. OVERALL METRIC COMPARISON PLOTS
# ============================================================

def plot_overall_summary(
    summary,
    available_metrics,
    output_prefix,
    comparison_title
):

    metrics_to_plot = [
        m for m in ["R2", "Accuracy", "RMSE", "MAE"]
        if m in available_metrics
        and summary[m].notna().any()
    ]

    if not metrics_to_plot:
        return

    fig, axes = plt.subplots(
        1,
        len(metrics_to_plot),
        figsize=(4.8 * len(metrics_to_plot), 4.5)
    )

    if len(metrics_to_plot) == 1:
        axes = [axes]

    colors = plt.cm.Set2(
        np.linspace(0, 1, len(summary))
    )

    for ax, metric in zip(axes, metrics_to_plot):

        bars = ax.bar(
            summary["Model"].astype(str),
            summary[metric],
            color=colors,
            edgecolor="black"
        )

        ax.set_title(
            f"Average {metric}",
            fontweight="bold"
        )

        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=25)

        for bar in bars:

            value = bar.get_height()

            if pd.notna(value):

                ax.annotate(
                    f"{value:.3f}",
                    xy=(
                        bar.get_x() + bar.get_width() / 2,
                        value
                    ),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9
                )

    plt.suptitle(
        comparison_title,
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"{output_prefix}_overall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 5. PER-TARGET HEATMAPS
# ============================================================

def plot_heatmaps(
    data,
    available_metrics,
    output_prefix,
    comparison_title
):

    heatmap_metrics = [
        m for m in ["R2", "Accuracy", "RMSE"]
        if m in available_metrics
        and data[m].notna().any()
    ]

    if not heatmap_metrics:
        return

    fig, axes = plt.subplots(
        1,
        len(heatmap_metrics),
        figsize=(
            6.8 * len(heatmap_metrics),
            max(5, 0.55 * data["Target"].nunique())
        )
    )

    if len(heatmap_metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, heatmap_metrics):

        pivot = data.pivot_table(
            index="Target",
            columns="Model",
            values=metric,
            observed=False
        )

        values = pivot.to_numpy()

        cmap = (
            "YlGnBu"
            if metric in ["R2", "Accuracy"]
            else "YlOrRd"
        )

        im = ax.imshow(
            values,
            cmap=cmap,
            aspect="auto"
        )

        ax.set_xticks(
            np.arange(len(pivot.columns))
        )

        ax.set_xticklabels(
            pivot.columns.astype(str),
            rotation=25,
            ha="right"
        )

        ax.set_yticks(
            np.arange(len(pivot.index))
        )

        ax.set_yticklabels(
            pivot.index,
            fontsize=9
        )

        ax.set_title(
            f"{metric} by Target & Model"
        )

        mid_val = np.nanmean(values)

        for i in range(values.shape[0]):
            for j in range(values.shape[1]):

                value = values[i, j]

                if pd.notna(value):

                    color = (
                        "white"
                        if value > mid_val
                        else "black"
                    )

                    ax.text(
                        j,
                        i,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        color=color,
                        fontsize=8
                    )

        fig.colorbar(
            im,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )

    plt.suptitle(
        comparison_title,
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"{output_prefix}_heatmaps.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 6. GROUPED BAR CHARTS PER TARGET
# ============================================================

def plot_grouped_by_target(
    data,
    metric,
    output_prefix
):

    if metric not in data.columns:
        return

    if not data[metric].notna().any():
        return

    pivot = data.pivot_table(
        index="Target",
        columns="Model",
        values=metric,
        observed=False
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(max(10, 0.9 * len(pivot)), 5.5),
        width=0.8,
        edgecolor="black"
    )

    ax.set_title(
        f"Per-Target Model Comparison ({metric})",
        fontweight="bold"
    )

    ax.set_ylabel(metric)
    ax.set_xlabel("Target Feature")

    ax.legend(
        title="Model",
        bbox_to_anchor=(1.01, 1),
        loc="upper left"
    )

    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR /
        f"{output_prefix}_grouped_{metric.lower()}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 7. RUN ONE COMPLETE COMPARISON EXPERIMENT
# ============================================================

def run_comparison(
    combined,
    selected_models,
    output_prefix,
    comparison_title
):

    data = prepare_comparison(
        combined,
        selected_models,
        comparison_title
    )

    if data.empty:
        return

    result = save_comparison(
        data,
        output_prefix,
        comparison_title
    )

    if result is None:
        return

    summary, available_metrics = result

    plot_overall_summary(
        summary,
        available_metrics,
        output_prefix,
        comparison_title
    )

    plot_heatmaps(
        data,
        available_metrics,
        output_prefix,
        comparison_title
    )

    plot_grouped_by_target(
        data,
        "Accuracy" if "Accuracy" in available_metrics else "R2",
        output_prefix
    )


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def compare_all():

    combined = load_clean_metrics()

    print("\nRecognized models:")
    print(
        combined.groupby("Model", observed=True)["Target"]
        .nunique()
        .to_string()
    )

    # EXPERIMENT A:
    # Conventional baselines + GRU 8-step

    run_comparison(
        combined=combined,
        selected_models=BASELINE_MODELS,
        output_prefix="comparison_A_baselines",
        comparison_title="Baseline Model Comparison"
    )

    # EXPERIMENT B:
    # GRU forecasting horizon comparison

    run_comparison(
        combined=combined,
        selected_models=GRU_HORIZONS,
        output_prefix="comparison_B_gru_horizons",
        comparison_title="GRU Forecasting Horizon Comparison"
    )

    print("\n" + "=" * 60)
    print("BOTH COMPARISON EXPERIMENTS COMPLETED")
    print("=" * 60)

    print(f"\nCSV files: {MODELS_DIR.resolve()}")
    print(f"Plots: {PLOTS_DIR.resolve()}")


if __name__ == "__main__":
    compare_all()
