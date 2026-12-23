from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import RobustScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import tensorflow as tf

Sequential = tf.keras.models.Sequential

LSTM = tf.keras.layers.LSTM
Dense = tf.keras.layers.Dense
Dropout = tf.keras.layers.Dropout

EarlyStopping = tf.keras.callbacks.EarlyStopping
ReduceLROnPlateau = tf.keras.callbacks.ReduceLROnPlateau
from tensorflow.keras.layers import (
    Add,
    Conv1D,
    Dense,
    Dropout,
    GRU,
    Input,
    LayerNormalization,
)
from tensorflow.keras.models import Model
from velachery_preprocess import compute_metrics, load_and_preprocess_velachery

OUT_DIR = Path("results/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK_STEPS = 8  # Past 8 readings (2 hours)
BATCH_SIZE = 128
EPOCHS = 80
SEED = 42  # Single model for Zynq-7000 FPGA feasibility

np.random.seed(SEED)
tf.random.set_seed(SEED)


def is_skewed_target(col_name: str) -> bool:
    low = col_name.lower()
    return any(k in low for k in ["pm2.5", "pm10", "no (", "co ("])


def build_gru_dataset(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_train: pd.DataFrame,
    Y_test: pd.DataFrame,
    targets: list[str],
    lookback: int = LOOKBACK_STEPS,
):
    cal_cols = [c for c in ["dayofweek", "hour_sin", "hour_cos", "month_sin", "month_cos"] if c in X_train.columns]
    lag1_cols = [f"{col}_lag1" for col in targets if f"{col}_lag1" in X_train.columns]

    def prep_features(X_df: pd.DataFrame) -> pd.DataFrame:
        df_f = X_df[lag1_cols + cal_cols].copy()
        for col in lag1_cols:
            if "wd" in col.lower() or "wind dir" in col.lower():
                rad = np.deg2rad(df_f[col])
                df_f[f"{col}_sin"] = np.sin(rad)
                df_f[f"{col}_cos"] = np.cos(rad)
                df_f = df_f.drop(columns=[col])
            else:
                if is_skewed_target(col):
                    df_f[col] = np.log1p(np.maximum(0.0, df_f[col]))
                diff1 = df_f[col].diff().fillna(0.0)
                df_f[f"{col}_diff1"] = diff1
                df_f[f"{col}_ewm4"] = df_f[col].ewm(span=4, adjust=False).mean()
        return df_f

    X_tr_df = prep_features(X_train)
    X_te_df = prep_features(X_test)

    wd_targets = [c for c in targets if "wd" in c.lower() or "wind dir" in c.lower()]
    non_wd_targets = [c for c in targets if c not in wd_targets]

    def prep_targets(Y_df: pd.DataFrame) -> pd.DataFrame:
        df_t = Y_df[non_wd_targets].copy()
        for col in non_wd_targets:
            if is_skewed_target(col):
                df_t[col] = np.log1p(np.maximum(0.0, df_t[col]))
        for wdc in wd_targets:
            rad = np.deg2rad(Y_df[wdc])
            df_t[f"{wdc}_sin"] = np.sin(rad)
            df_t[f"{wdc}_cos"] = np.cos(rad)
        return df_t

    Y_tr_df = prep_targets(Y_train)
    model_target_cols = list(Y_tr_df.columns)

    # Residual t-1 anchor in the exact same transformed space
    def prep_lag1_anchor(X_df: pd.DataFrame) -> pd.DataFrame:
        df_a = pd.DataFrame(index=X_df.index)
        for col in non_wd_targets:
            vals = X_df[f"{col}_lag1"]
            if is_skewed_target(col):
                vals = np.log1p(np.maximum(0.0, vals))
            df_a[col] = vals
        for wdc in wd_targets:
            rad = np.deg2rad(X_df[f"{wdc}_lag1"])
            df_a[f"{wdc}_sin"] = np.sin(rad)
            df_a[f"{wdc}_cos"] = np.cos(rad)
        return df_a[model_target_cols]

    A_tr_df = prep_lag1_anchor(X_train)
    A_te_df = prep_lag1_anchor(X_test)

    x_scaler = RobustScaler()
    y_scaler = RobustScaler()

    X_tr_scaled = x_scaler.fit_transform(X_tr_df)
    X_te_scaled = x_scaler.transform(X_te_df)

    Y_tr_scaled = y_scaler.fit_transform(Y_tr_df)
    A_tr_scaled = y_scaler.transform(A_tr_df)
    A_te_scaled = y_scaler.transform(A_te_df)

    def make_windows(X_arr, A_arr, Y_arr=None):
        X_seq, A_seq, Y_seq = [], [], []
        for i in range(lookback - 1, len(X_arr)):
            X_seq.append(X_arr[i - lookback + 1 : i + 1])
            A_seq.append(A_arr[i])
            if Y_arr is not None:
                Y_seq.append(Y_arr[i])
        return (
            np.asarray(X_seq, dtype=np.float32),
            np.asarray(A_seq, dtype=np.float32),
            np.asarray(Y_seq, dtype=np.float32) if Y_arr is not None else None,
        )

    X_tr_seq, A_tr_seq, Y_tr_seq = make_windows(X_tr_scaled, A_tr_scaled, Y_tr_scaled)

    pad = lookback - 1
    X_te_padded = np.vstack([X_tr_scaled[-pad:], X_te_scaled])
    A_te_padded = np.vstack([A_tr_scaled[-pad:], A_te_scaled])
    X_te_seq, A_te_seq, _ = make_windows(X_te_padded, A_te_padded, None)

    return X_tr_seq, A_tr_seq, Y_tr_seq, X_te_seq, A_te_seq, y_scaler, model_target_cols, wd_targets


def make_weighted_loss(model_target_cols: list[str]):
    weights = []
    for col in model_target_cols:
        low = col.lower()
        if "wd" in low or "wind dir" in low or low.startswith("ws"):
            weights.append(0.40)
        else:
            weights.append(1.20)
    w_tensor = tf.constant(weights, dtype=tf.float32)

    def loss_fn(y_true, y_pred):
        err = y_true - y_pred
        abs_err = tf.abs(err)
        delta = 0.75
        huber = tf.where(abs_err <= delta, 0.5 * tf.square(err), delta * (abs_err - 0.5 * delta))
        rel = abs_err / (tf.abs(y_true) + 0.75)
        return tf.reduce_mean((0.80 * huber + 0.20 * rel) * w_tensor, axis=-1)

    return loss_fn


def build_fpga_gru(n_steps: int, n_features: int, n_outputs: int, loss_fn) -> Model:
    seq_in = Input(shape=(n_steps, n_features), name="seq_input")
    anchor_in = Input(shape=(n_outputs,), name="lag1_anchor")

    # Hardware-friendly causal Conv1D + ReLU
    c = Conv1D(filters=48, kernel_size=3, padding="causal", activation="relu")(seq_in)
    c = LayerNormalization()(c)

    # Unidirectional GRU stack (streams step-by-step on Zynq PL)
    x = GRU(96, return_sequences=True)(c)
    x = Dropout(0.15)(x)
    x = GRU(48, return_sequences=False)(x)
    x = LayerNormalization()(x)

    x = Dense(64, activation="relu")(x)
    delta = Dense(n_outputs, activation="linear", name="delta_pred")(x)

    out = Add(name="residual_output")([anchor_in, delta])

    model = Model(inputs=[seq_in, anchor_in], outputs=out)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=8e-4, weight_decay=1e-4),
        loss=loss_fn,
        metrics=["mae"],
    )
    return model


def run_gru_fpga():
    X_train, X_test, Y_train, Y_test, targets = load_and_preprocess_velachery()

    (
        X_tr_seq, A_tr_seq, Y_tr_seq,
        X_te_seq, A_te_seq,
        y_scaler, model_target_cols, wd_targets,
    ) = build_gru_dataset(X_train, X_test, Y_train, Y_test, targets, lookback=LOOKBACK_STEPS)

    val_idx = int(len(X_tr_seq) * 0.9)
    X_tr_s, X_val_s = X_tr_seq[:val_idx], X_tr_seq[val_idx:]
    A_tr_s, A_val_s = A_tr_seq[:val_idx], A_tr_seq[val_idx:]
    Y_tr_s, Y_val_s = Y_tr_seq[:val_idx], Y_tr_seq[val_idx:]

    loss_fn = make_weighted_loss(model_target_cols)
    model = build_fpga_gru(X_tr_seq.shape[1], X_tr_seq.shape[2], len(model_target_cols), loss_fn)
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

    y_pred_scaled = model.predict([X_te_seq, A_te_seq], batch_size=256, verbose=0)
    y_pred_raw = pd.DataFrame(y_scaler.inverse_transform(y_pred_scaled), index=Y_test.index, columns=model_target_cols)

    preds_test = pd.DataFrame(index=Y_test.index)
    for col in targets:
        if col in wd_targets:
            sin_p = y_pred_raw[f"{col}_sin"].to_numpy()
            cos_p = y_pred_raw[f"{col}_cos"].to_numpy()
            preds_test[col] = (np.rad2deg(np.arctan2(sin_p, cos_p)) + 360.0) % 360.0
        else:
            vals = y_pred_raw[col].to_numpy()
            if is_skewed_target(col):
                vals = np.expm1(np.maximum(0.0, vals))
            else:
                vals = np.maximum(0.0, vals)
            if col.strip().lower().startswith("rh"):
                vals = np.minimum(100.0, vals)
            preds_test[col] = vals

    rows = []
    for col in targets:
        m = compute_metrics(Y_test[col].to_numpy(), preds_test[col].to_numpy(), target_name=col)
        m["Model"] = "GRU_FPGA_8step"
        m["Target"] = col
        rows.append(m)

    metric_cols = ["MAE", "MSE", "RMSE", "R2", "MAPE", "Accuracy"]
    metrics_df = pd.DataFrame(rows)[["Model", "Target"] + metric_cols]
    print("\n=== FPGA-READY UNIDIRECTIONAL GRU METRICS (PER TARGET) ===")
    print(metrics_df.to_string(index=False))

    poll_mask = ~metrics_df["Target"].str.lower().str.startswith(("rh", "ws", "wd"))
    poll_avg = metrics_df[poll_mask][metric_cols].mean(numeric_only=True).round(4).to_dict()
    poll_avg.update({"Model": "GRU_FPGA_8step", "Target": "MEAN_POLLUTANTS_ONLY (8)"})

    all_avg = metrics_df[metric_cols].mean(numeric_only=True).round(4).to_dict()
    all_avg.update({"Model": "GRU_FPGA_8step", "Target": "MEAN_ALL_FEATURES (11)"})

    print("\n=== SUMMARY AVERAGES ===")
    print(pd.DataFrame([poll_avg, all_avg])[["Model", "Target"] + metric_cols].to_string(index=False))

    metrics_df.to_csv(OUT_DIR / "metrics_gru_fpga.csv", index=False)
    preds_test.to_csv(OUT_DIR / "preds_gru_fpga.csv")
    model.save(OUT_DIR / "gru_fpga_8step.keras")


if __name__ == "__main__":
    run_gru_fpga()