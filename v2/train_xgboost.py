from pathlib import Path
import pandas as pd
from xgboost import XGBRegressor
from velachery_preprocess import load_and_preprocess_velachery, compute_metrics

OUT_DIR = Path("results/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_xgboost():
    X_train, X_test, Y_train, Y_test, targets = load_and_preprocess_velachery()

    rows = []
    preds_test = pd.DataFrame(index=Y_test.index)

    for col in targets:
        model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
        )
        model.fit(X_train, Y_train[col])
        y_pred = model.predict(X_test)
        preds_test[col] = y_pred

        m = compute_metrics(Y_test[col].to_numpy(), y_pred, target_name=col)
        m["Model"] = "XGBoost"
        m["Target"] = col
        rows.append(m)

    cols_order = ["Model", "Target", "MAE", "MSE", "RMSE", "R2", "MAPE", "Accuracy"]
    metrics_df = pd.DataFrame(rows)[cols_order]
    print("=== XGBOOST METRICS (PER TARGET) ===")
    print(metrics_df.to_string(index=False))

    avg_row = metrics_df[["MAE", "MSE", "RMSE", "R2", "MAPE", "Accuracy"]].mean(numeric_only=True).round(4).to_dict()
    avg_row["Model"] = "XGBoost"
    avg_row["Target"] = "MEAN_ALL_FEATURES"
    print("\n=== XGBOOST AVERAGE METRICS ===")
    print(pd.DataFrame([avg_row]).to_string(index=False))

    metrics_df.to_csv(OUT_DIR / "metrics_xgboost.csv", index=False)
    preds_test.to_csv(OUT_DIR / "preds_xgboost.csv")


if __name__ == "__main__":
    run_xgboost()