from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import RobustScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Add,
    Conv1D,
    Dense,
    Dropout,
    GRU,
    Input,
    LayerNormalization,
    RepeatVector,
    Reshape,
)
from tensorflow.keras.models import Model
from velachery_preprocess import compute_metrics, load_and_preprocess_velachery

OUT_DIR = Path("results/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 15-min intervals: 1h=4, 2h=8, 3h=12, 6h=24, 12h=48, 24h=96
HORIZONS = {
    "1h": 4,
    "2h": 8,
    "3h": 12,
    "6h": 24,
    "12h": 48,
    "24h": 96,
}
HORIZON_LABELS = list(HORIZONS.keys())
HORIZON_STEPS = [HORIZONS[k] for k in HORIZON_LABELS]
N_HORIZONS = len(HORIZON_STEPS)

# FPGA-feasible window: 16 steps = 4 hours (lower to 12 if Zynq-7000 BRAM is tight)
LOOKBACK_STEPS = 16
BATCH_SIZE = 128
EPOCHS = 80
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)


def is_skewed_target(col_name: str) -> bool:
    low = col_name.lower()
    return any(k in low for k in ["pm2.5", "pm10", "no (", "co ("])


def is_wd_target(col_name: str) -> bool:
    low = col_name.lower()
    return "wd" in low or "wind dir" in low


def build_multistep_gru_dataset(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_train: pd.DataFrame,
    Y_test: pd.DataFrame,
    targets: list[str],
    lookback: int = LOOKBACK_STEPS,
    horizon_steps: list[int] = HORIZON_STEPS,
):
    cal_cols = [
        c for c in ["dayofweek", "hour_sin", "hour_cos", "month_sin", "month_cos"]
        if c in X_train.columns
    ]
    # Pulls lag1 for ALL targets PLUS input-only features (AT, RF, SR, BP, RH)
    lag1_cols = [
        c for c in X_train.columns
        if c.endswith("_lag1") and not c.startswith(("wd_sin", "wd_cos"))
    ]

    def prep_features(X_df: pd.DataFrame) -> pd.DataFrame:
        df_f = X_df[lag1_cols + cal_cols].copy()
        for col in lag1_cols:
            if is_wd_target(col):
                rad = np.deg2rad(df_f[col])
                df_f[f"{col}_sin"] = np.sin(rad)
                df_f[f"{col}_cos"] = np.cos(rad)
                df_f = df_f.drop(columns=[col])
            else:
                if is_skewed_target(col):
                    df_f[col] = np.log1p(np.maximum(0.0, df_f[col]))
                df_f[f"{col}_diff1"] = df_f[col].diff().fillna(0.0)
                df_f[f"{col}_ewm4"] = df_f[col].ewm(span=4, adjust=False).mean()
        return df_f

    X_tr_df = prep_features(X_train)
    X_te_df = prep_features(X_test)

    wd_targets = [c for c in targets if is_wd_target(c)]
    non_wd_targets = [c for c in targets if c not in wd_targets]

    def prep_targets_frame(Y_df: pd.DataFrame) -> pd.DataFrame:
        df_t = pd.DataFrame(index=Y_df.index)
        for col in non_wd_targets:
            vals = Y_df[col].astype(float)
            if is_skewed_target(col):
                vals = np.log1p(np.maximum(0.0, vals))
            df_t[col] = vals
        for wdc in wd_targets:
            rad = np.deg2rad(Y_df[wdc].astype(float))
            df_t[f"{wdc}_sin"] = np.sin(rad)
            df_t[f"{wdc}_cos"] = np.cos(rad)
        return df_t

    Y_tr_df = prep_targets_frame(Y_train)
    model_target_cols = list(Y_tr_df.columns)
    n_out = len(model_target_cols)

    # Anchor at current step t (transformed space) for residual delta prediction
    def prep_anchor_frame(X_df: pd.DataFrame) -> pd.DataFrame:
        df_a = pd.DataFrame(index=X_df.index)
        for col in non_wd_targets:
            vals = X_df[f"{col}_lag1"].astype(float)
            if is_skewed_target(col):
                vals = np.log1p(np.maximum(0.0, vals))
            df_a[col] = vals
        for wdc in wd_targets:
            rad = np.deg2rad(X_df[f"{wdc}_lag1"].astype(float))
            df_a[f"{wdc}_sin"] = np.sin(rad)
            df_a[f"{wdc}_cos"] = np.cos(rad)
        return df_a[model_target_cols]

    A_tr_df = prep_anchor_frame(X_train)
    A_te_df = prep_anchor_frame(X_test)

    x_scaler = RobustScaler()
    y_scaler = RobustScaler()

    X_tr_scaled = x_scaler.fit_transform(X_tr_df)
    X_te_scaled = x_scaler.transform(X_te_df)

    # Fit y_scaler on 2D rows, then reshape to (N, H, n_out)
    Y_tr_scaled = y_scaler.fit_transform(Y_tr_df)
    A_tr_scaled = y_scaler.transform(A_tr_df)
    A_te_scaled = y_scaler.transform(A_te_df)

    max_h = max(horizon_steps)

    def build_train_windows(X_arr, A_arr, Y_arr):
        X_seq, A_seq, Y_seq = [], [], []
        end_idx = len(X_arr) - max_h
        for i in range(lookback - 1, end_idx):
            X_seq.append(X_arr[i - lookback + 1 : i + 1])
            A_seq.append(A_arr[i])
            Y_seq.append([Y_arr[i + h] for h in horizon_steps])
        return (
            np.asarray(X_seq, dtype=np.float32),
            np.asarray(A_seq, dtype=np.float32),
            np.asarray(Y_seq, dtype=np.float32),
        )

    def build_test_windows(X_tr_s, A_tr_s, X_te_s, A_te_s):
        pad = lookback - 1
        X_all = np.vstack([X_tr_s[-pad:], X_te_s])
        A_all = np.vstack([A_tr_s[-pad:], A_te_s])
        offset = pad

        X_seq, A_seq = [], []
        truth_by_h = {h: [] for h in HORIZON_LABELS}
        index_by_h = {h: [] for h in HORIZON_LABELS}

        # Keep test origins where all horizons up to 24h (96 steps) exist in Y_test
        for t_idx in range(len(X_te_s) - max_h):
            g_idx = offset + t_idx
            X_seq.append(X_all[g_idx - lookback + 1 : g_idx + 1])
            A_seq.append(A_all[g_idx])
            for label, h in HORIZONS.items():
                truth_by_h[label].append(Y_test.iloc[t_idx + h])
                index_by_h[label].append(Y_test.index[t_idx + h])

        truth_dfs = {
            label: pd.DataFrame(rows, index=pd.DatetimeIndex(index_by_h[label]))[targets]
            for label, rows in truth_by_h.items()
        }
        eval_indices = {label: pd.DatetimeIndex(idx) for label, idx in index_by_h.items()}
        return (
            np.asarray(X_seq, dtype=np.float32),
            np.asarray(A_seq, dtype=np.float32),
            eval_indices,
            truth_dfs,
        )

    X_tr_seq, A_tr_seq, Y_tr_seq = build_train_windows(X_tr_scaled, A_tr_scaled, Y_tr_scaled)
    X_te_seq, A_te_seq, eval_indices, truth_by_h = build_test_windows(
        X_tr_scaled, A_tr_scaled, X_te_scaled, A_te_scaled
    )

    return (
        X_tr_seq, A_tr_seq, Y_tr_seq,
        X_te_seq, A_te_seq, eval_indices, truth_by_h,
        y_scaler, model_target_cols, wd_targets, n_out,
    )


def make_weighted_loss(model_target_cols: list[str], n_horizons: int):
    per_target_w = []
    for col in model_target_cols:
        low = col.lower()
        if "wd" in low or "wind dir" in low or low.startswith("ws"):
            per_target_w.append(0.40)
        else:
            per_target_w.append(1.20)

    # Dynamic horizon weighting from 1.15 (1h) down to 0.80 (24h)
    h_weights = np.linspace(1.15, 0.80, n_horizons, dtype=np.float32).reshape(1, n_horizons, 1)
    t_weights = np.array(per_target_w, dtype=np.float32).reshape(1, 1, len(model_target_cols))
    w_tensor = tf.constant(h_weights * t_weights, dtype=tf.float32)

    def loss_fn(y_true, y_pred):
        err = y_true - y_pred
        abs_err = tf.abs(err)
        delta = 0.75
        huber = tf.where(abs_err <= delta, 0.5 * tf.square(err), delta * (abs_err - 0.5 * delta))
        rel = abs_err / (tf.abs(y_true) + 0.75)
        return tf.reduce_mean((0.80 * huber + 0.20 * rel) * w_tensor)

    return loss_fn


def build_fpga_multistep_gru(
    n_steps: int,
    n_features: int,
    n_outputs: int,
    n_horizons: int,
    loss_fn,
) -> Model:
    seq_in = Input(shape=(n_steps, n_features), name="seq_input")
    anchor_in = Input(shape=(n_outputs,), name="anchor_t0")

    c = Conv1D(filters=32, kernel_size=3, padding="causal", activation="relu")(seq_in)
    c = LayerNormalization()(c)

    # Compact unidirectional GRU stack for Zynq-7000 PL feasibility
    x = GRU(64, return_sequences=True)(c)
    x = Dropout(0.15)(x)
    x = GRU(32, return_sequences=False)(x)
    x = LayerNormalization()(x)

    x = Dense(64, activation="relu")(x)
    delta = Dense(n_horizons * n_outputs, activation="linear", name="delta_flat")(x)
    delta = Reshape((n_horizons, n_outputs), name="delta_horizons")(delta)

    anchor_tiled = RepeatVector(n_horizons)(anchor_in)
    out = Add(name="residual_horizons")([anchor_tiled, delta])

    model = Model(inputs=[seq_in, anchor_in], outputs=out)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=8e-4, weight_decay=1e-4),
        loss=loss_fn,
        metrics=["mae"],
    )
    return model


def decode_horizon_predictions(
    pred_scaled_h: np.ndarray,
    y_scaler: RobustScaler,
    model_target_cols: list[str],
    targets: list[str],
    wd_targets: list[str],
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    raw = pd.DataFrame(
        y_scaler.inverse_transform(pred_scaled_h),
        index=index,
        columns=model_target_cols,
    )
    out = pd.DataFrame(index=index)
    for col in targets:
        if col in wd_targets:
            sin_p = raw[f"{col}_sin"].to_numpy()
            cos_p = raw[f"{col}_cos"].to_numpy()
            out[col] = (np.rad2deg(np.arctan2(sin_p, cos_p)) + 360.0) % 360.0
        else:
            vals = raw[col].to_numpy()
            if is_skewed_target(col):
                vals = np.expm1(np.maximum(0.0, vals))
            else:
                vals = np.maximum(0.0, vals)
            if col.strip().lower().startswith("rh"):
                vals = np.minimum(100.0, vals)
            out[col] = vals
    return out


def run_gru_fpga_multistep():
    X_train, X_test, Y_train, Y_test, targets = load_and_preprocess_velachery()

    (
        X_tr_seq, A_tr_seq, Y_tr_seq,
        X_te_seq, A_te_seq, eval_indices, truth_by_h,
        y_scaler, model_target_cols, wd_targets, n_out,
    ) = build_multistep_gru_dataset(
        X_train, X_test, Y_train, Y_test, targets,
        lookback=LOOKBACK_STEPS, horizon_steps=HORIZON_STEPS,
    )

    val_idx = int(len(X_tr_seq) * 0.9)
    X_tr_s, X_val_s = X_tr_seq[:val_idx], X_tr_seq[val_idx:]
    A_tr_s, A_val_s = A_tr_seq[:val_idx], A_tr_seq[val_idx:]
    Y_tr_s, Y_val_s = Y_tr_seq[:val_idx], Y_tr_seq[val_idx:]

    loss_fn = make_weighted_loss(model_target_cols, N_HORIZONS)
    model = build_fpga_multistep_gru(
        X_tr_seq.shape[1], X_tr_seq.shape[2], n_out, N_HORIZONS, loss_fn
    )
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1),
    ]

    model.fit(
        [X_tr_s, A_tr_s], Y_tr_s,
        validation_data=([X_val_s, A_val_s], Y_val_s),
        epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True,
        callbacks=callbacks, verbose=1,
    )

    y_pred_scaled = model.predict([X_te_seq, A_te_seq], batch_size=256, verbose=0)  # (N, H, n_out)

    all_rows = []
    summary_rows = []
    metric_cols = ["MAE", "MSE", "RMSE", "R2", "MAPE", "Accuracy"]

    for h_idx, h_label in enumerate(HORIZON_LABELS):
        preds_h = decode_horizon_predictions(
            y_pred_scaled[:, h_idx, :],
            y_scaler,
            model_target_cols,
            targets,
            wd_targets,
            eval_indices[h_label],
        )
        truth_h = truth_by_h[h_label]
        preds_h.to_csv(OUT_DIR / f"preds_gru_fpga_{h_label}.csv")

        h_rows = []
        for col in targets:
            m = compute_metrics(truth_h[col].to_numpy(), preds_h[col].to_numpy(), target_name=col)
            row = {
                "Model": f"GRU_FPGA_{h_label}",
                "Horizon": h_label,
                "Target": col,
                **{k: m.get(k, np.nan) for k in metric_cols},
            }
            h_rows.append(row)
            all_rows.append(row)

        h_df = pd.DataFrame(h_rows)
        print(f"\n=== GRU FPGA METRICS ({h_label} AHEAD, lookback={LOOKBACK_STEPS} steps) ===")
        print(h_df[["Model", "Horizon", "Target"] + metric_cols].to_string(index=False))

        acc_mean = float(h_df["Accuracy"].mean())
        r2_mean = float(h_df["R2"].mean())
        rmse_mean = float(h_df["RMSE"].mean())
        summary_rows.append({
            "Horizon": h_label,
            "Lookback_Steps": LOOKBACK_STEPS,
            "Mean_Accuracy": round(acc_mean, 4),
            "Mean_R2": round(r2_mean, 4),
            "Mean_RMSE": round(rmse_mean, 4),
        })

    metrics_all_df = pd.DataFrame(all_rows)
    metrics_all_df.to_csv(OUT_DIR / "metrics_gru_fpga_multistep_24h.csv", index=False)

    summary_df = pd.DataFrame(summary_rows)
    print("\n=== HORIZON ACCURACY SUMMARY (UP TO 24h) ===")
    print(summary_df.to_string(index=False))
    summary_df.to_csv(OUT_DIR / "summary_gru_fpga_horizons_24h.csv", index=False)

    model.save(OUT_DIR / f"gru_fpga_multistep_24h_{LOOKBACK_STEPS}step.keras")


if __name__ == "__main__":
    run_gru_fpga_multistep()