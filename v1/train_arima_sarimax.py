from pathlib import Path
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from velachery_preprocess import load_and_preprocess_velachery, compute_metrics

OUT_DIR = Path("results/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_arima():
    _, _, Y_train, Y_test, targets = load_and_preprocess_velachery()

    order = (2, 1, 2)
    model_label = f"ARIMA{order}"

    rows = []
    preds_test = pd.DataFrame(index=Y_test.index)

    for col in targets:
        tr_series = Y_train[col].astype(float).asfreq("15min").interpolate(method="linear").bfill().ffill()
        te_series = Y_test[col].astype(float).asfreq("15min").interpolate(method="linear").bfill().ffill()

        model = SARIMAX(
            tr_series,
            order=order,
            freq="15min",
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fit_res = model.fit(disp=False, maxiter=100)

        # Warm-start test evaluation with the last 24 train intervals to avoid d=1 initialization spikes
        hist_plus_test = pd.concat([tr_series.iloc[-24:], te_series], axis=0)
        te_ext = fit_res.apply(hist_plus_test, refit=False)
        y_pred = te_ext.fittedvalues.loc[te_series.index].to_numpy()
        preds_test[col] = y_pred

        m = compute_metrics(te_series.to_numpy(), y_pred, target_name=col)
        m["Model"] = model_label
        m["Target"] = col
        rows.append(m)

    metric_cols = ["MAE", "MSE", "RMSE", "R2", "MAPE", "Accuracy"]
    metrics_df = pd.DataFrame(rows)[["Model", "Target"] + metric_cols]
    print("=== ARIMA METRICS (PER TARGET) ===")
    print(metrics_df.to_string(index=False))

    avg_row = metrics_df[metric_cols].mean(numeric_only=True).round(4).to_dict()
    avg_row["Model"] = model_label
    avg_row["Target"] = "MEAN_ALL_FEATURES"
    print("\n=== ARIMA AVERAGE METRICS ===")
    print(pd.DataFrame([avg_row])[["Model", "Target"] + metric_cols].to_string(index=False))

    metrics_df.to_csv(OUT_DIR / "metrics_arima.csv", index=False)
    preds_test.to_csv(OUT_DIR / "preds_arima.csv")


if __name__ == "__main__":
    run_arima()