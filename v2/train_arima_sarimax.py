from pathlib import Path
import warnings
import joblib
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from velachery_preprocess import load_and_preprocess_velachery, compute_metrics

warnings.filterwarnings("ignore")

OUT_DIR = Path("results/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARIMA_DIR = OUT_DIR / "arima"
ARIMA_DIR.mkdir(parents=True, exist_ok=True)

USE_DAILY_SEASONALITY = False


def safe_target_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name).strip("_")


def run_arima():
    # Matches your updated XGBoost & LightGBM pipeline (80/20 split, leakage-free)
    _, _, Y_train, Y_test, targets = load_and_preprocess_velachery()

    order = (2, 1, 2)
    seasonal_order = (1, 0, 1, 96) if USE_DAILY_SEASONALITY else (0, 0, 0, 0)
    model_label = f"ARIMA{order}" if not USE_DAILY_SEASONALITY else f"SARIMAX{order}x{seasonal_order}"

    rows = []
    preds_test = pd.DataFrame(index=Y_test.index)

    for col in targets:
        tr_series = Y_train[col].astype(float).interpolate(method="linear").bfill().ffill()
        te_series = Y_test[col].astype(float).interpolate(method="linear").bfill().ffill()

        model = SARIMAX(
            tr_series,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

        fit_res = model.fit(disp=False, maxiter=100)

        # Evaluate on untouched test set conditioned on historical series (no refit)
        te_ext = fit_res.apply(te_series, refit=False)
        y_pred = te_ext.fittedvalues.to_numpy()
        preds_test[col] = y_pred

        m = compute_metrics(te_series.to_numpy(), y_pred, target_name=col)
        m["Model"] = model_label
        m["Target"] = col
        rows.append(m)

        joblib.dump(fit_res, ARIMA_DIR / f"arima_{safe_target_name(col)}.joblib")

    cols_order = ["Model", "Target", "MAE", "MSE", "RMSE", "R2", "MAPE", "Accuracy"]
    metrics_df = pd.DataFrame(rows)[cols_order]
    print(f"=== {model_label} METRICS (PER TARGET) ===")
    print(metrics_df.to_string(index=False))

    avg_row = metrics_df[["MAE", "MSE", "RMSE", "R2", "MAPE", "Accuracy"]].mean(numeric_only=True).round(4).to_dict()
    avg_row["Model"] = model_label
    avg_row["Target"] = "MEAN_ALL_FEATURES"
    print(f"\n=== {model_label} AVERAGE METRICS ===")
    print(pd.DataFrame([avg_row]).to_string(index=False))

    metrics_df.to_csv(OUT_DIR / "metrics_arima.csv", index=False)
    preds_test.to_csv(OUT_DIR / "preds_arima.csv")


if __name__ == "__main__":
    run_arima()