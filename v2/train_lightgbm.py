from pathlib import Path
import pandas as pd
from lightgbm import LGBMRegressor
from velachery_preprocess import load_and_preprocess_velachery, compute_metrics

OUT_DIR = Path("results/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_lightgbm():
    X_train, X_test, Y_train, Y_test, targets = load_and_preprocess_velachery()

    rows = []
    preds_test = pd.DataFrame(index=Y_test.index)

    for col in targets:
        model = LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, Y_train[col])
        y_pred = model.predict(X_test)
        preds_test[col] = y_pred

        m = compute_metrics(Y_test[col].to_numpy(), y_pred, target_name=col)
        m["Model"] = "LightGBM"
        m["Target"] = col
        rows.append(m)

    cols_order = ["Model", "Target", "MAE", "MSE", "RMSE", "R2", "MAPE", "Accuracy"]
    metrics_df = pd.DataFrame(rows)[cols_order]
    print("=== LIGHTGBM METRICS (PER TARGET) ===")
    print(metrics_df.to_string(index=False))

    avg_row = metrics_df[["MAE", "MSE", "RMSE", "R2", "MAPE", "Accuracy"]].mean(numeric_only=True).round(4).to_dict()
    avg_row["Model"] = "LightGBM"
    avg_row["Target"] = "MEAN_ALL_FEATURES"
    print("\n=== LIGHTGBM AVERAGE METRICS ===")
    print(pd.DataFrame([avg_row]).to_string(index=False))

    metrics_df.to_csv(OUT_DIR / "metrics_lightgbm.csv", index=False)
    preds_test.to_csv(OUT_DIR / "preds_lightgbm.csv")


if __name__ == "__main__":
    run_lightgbm()