from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import RobustScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Add,
    Bidirectional,
    Concatenate,
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    LayerNormalization,
    LSTM,
    Multiply,
    Softmax,
)
from tensorflow.keras.models import Model
from velachery_preprocess import compute_metrics, load_and_preprocess_velachery

OUT_DIR = Path("results/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK_STEPS = 32  # 32 * 15 min = 8 hours context
BATCH_SIZE = 128
EPOCHS = 80
SEEDS = [42, 102, 2026]


def build_sequence_dataset(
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
                diff1 = df_f[col].diff().fillna(0.0)
                df_f[f"{col}_diff1"] = diff1
                df_f[f"{col}_diff2"] = diff1.diff().fillna(0.0)
                df_f[f"{col}_ewm4"] = df_f[col].ewm(span=4, adjust=False).mean()
        return df_f

    X_tr_df = prep_features(X_train)
    X_te_df = prep_features(X_test)

    wd_targets = [c for c in targets if "wd" in c.lower() or "wind dir" in c.lower()]
    non_wd_targets = [c for c in targets if c not in wd_targets]

    def prep_targets(Y_df: pd.DataFrame) -> pd.DataFrame:
        df_t = Y_df[non_wd_targets].copy()
        for wdc in wd_targets:
            rad = np.deg2rad(Y_df[wdc])
            df_t[f"{wdc}_sin"] = np.sin(rad)
            df_t[f"{wdc}_cos"] = np.cos(rad)
        return df_t

    Y_tr_df = prep_targets(Y_train)
    model_target_cols = list(Y_tr_df.columns)

    def prep_lag1_anchor(X_df: pd.DataFrame) -> pd.DataFrame:
        df_a = pd.DataFrame(index=X_df.index)
        for col in non_wd_targets:
            df_a[col] = X_df[f"{col}_lag1"]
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

    def make_windows(X_arr: np.ndarray, A_arr: np.ndarray, Y_arr: np.ndarray = None):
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

    X_te_padded = np.vstack([X_tr_scaled[-(lookback - 1) :], X_te_scaled])
    A_te_padded = np.vstack([A_tr_scaled[-(lookback - 1) :], A_te_scaled])
    X_te_seq, A_te_seq, _ = make_windows(X_te_padded, A_te_padded, None)

    return X_tr_seq, A_tr_seq, Y_tr_seq, X_te_seq, A_te_seq, y_scaler, model_target_cols, wd_targets


def make_weighted_huber_rel_loss(model_target_cols: list[str]):
    # Down-weight stochastic wind turbulence slightly so pollutants converge fully without premature early-stopping
    weights = []
    for col in model_target_cols:
        low = col.lower()
        if "wd" in low or "wind dir" in low or low.startswith("ws"):
            weights.append(0.45)
        else:
            weights.append(1.15)
    w_tensor = tf.constant(weights, dtype=tf.float32)

    def loss_fn(y_true, y_pred):
        err = y_true - y_pred
        abs_err = tf.abs(err)
        delta = 0.75
        huber = tf.where(abs_err <= delta, 0.5 * tf.square(err), delta * (abs_err - 0.5 * delta))
        rel = abs_err / (tf.abs(y_true) + 0.75)
        per_target = (0.85 * huber + 0.15 * rel) * w_tensor
        return tf.reduce_mean(per_target, axis=-1)

    return loss_fn


def build_cnn_bilstm_attention(n_steps: int, n_features: int, n_outputs: int, loss_fn, seed: int) -> Model:
    tf.keras.utils.set_random_seed(seed)

    seq_in = Input(shape=(n_steps, n_features), name="seq_input")
    anchor_in = Input(shape=(n_outputs,), name="lag1_anchor")

    # Local 45-min causal convolution to sharpen pollutant turning points
    c = Conv1D(filters=96, kernel_size=3, padding="causal", activation="swish")(seq_in)
    c = LayerNormalization()(c)

    x = Bidirectional(LSTM(128, return_sequences=True))(c)
    x = LayerNormalization()(x)
    x = Dropout(0.12)(x)

    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    x = LayerNormalization()(x)

    # Temporal Attention + last-step skip
    attn_scores = Dense(1, activation="tanh")(x)
    attn_weights = Softmax(axis=1)(attn_scores)
    context = GlobalAveragePooling1D()(Multiply()([x, attn_weights]))
    last_step = x[:, -1, :]

    merged = Concatenate()([context, last_step])
    merged = Dense(128, activation="swish")(merged)
    merged = Dropout(0.1)(merged)
    delta = Dense(n_outputs, activation="linear", name="delta_pred")(merged)

    out = Add(name="residual_output")([anchor_in, delta])

    model = Model(inputs=[seq_in, anchor_in], outputs=out)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=8e-4, weight_decay=1e-4),
        loss=loss_fn,
        metrics=["mae"],
    )
    return model


def run_lstm():
    X_train, X_test, Y_train, Y_test, targets = load_and_preprocess_velachery()

    (
        X_tr_seq,
        A_tr_seq,
        Y_tr_seq,
        X_te_seq,
        A_te_seq,
        y_scaler,
        model_target_cols,
        wd_targets,
    ) = build_sequence_dataset(X_train, X_test, Y_train, Y_test, targets, lookback=LOOKBACK_STEPS)

    val_split_idx = int(len(X_tr_seq) * 0.9)
    X_tr_sub, X_val_sub = X_tr_seq[:val_split_idx], X_tr_seq[val_split_idx:]
    A_tr_sub, A_val_sub = A_tr_seq[:val_split_idx], A_tr_seq[val_split_idx:]
    Y_tr_sub, Y_val_sub = Y_tr_seq[:val_split_idx], Y_tr_seq[val_split_idx:]

    loss_fn = make_weighted_huber_rel_loss(model_target_cols)
    ensemble_preds_scaled = np.zeros((len(X_te_seq), len(model_target_cols)), dtype=np.float64)

    for idx, seed in enumerate(SEEDS, start=1):
        print(f"\n--- Training Residual CNN-BiLSTM-Attention ({idx}/{len(SEEDS)}, seed={seed}) ---")
        model = build_cnn_bilstm_attention(
            n_steps=X_tr_seq.shape[1],
            n_features=X_tr_seq.shape[2],
            n_outputs=len(model_target_cols),
            loss_fn=loss_fn,
            seed=seed,
        )

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1),
        ]

        model.fit(
            [X_tr_sub, A_tr_sub],
            Y_tr_sub,
            validation_data=([X_val_sub, A_val_sub], Y_val_sub),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            shuffle=True,
            callbacks=callbacks,
            verbose=1,
        )

        ensemble_preds_scaled += model.predict([X_te_seq, A_te_seq], batch_size=256, verbose=0) / len(SEEDS)

    y_pred_raw = pd.DataFrame(y_scaler.inverse_transform(ensemble_preds_scaled), index=Y_test.index, columns=model_target_cols)

    preds_test = pd.DataFrame(index=Y_test.index)
    for col in targets:
        if col in wd_targets:
            sin_p = y_pred_raw[f"{col}_sin"].to_numpy()
            cos_p = y_pred_raw[f"{col}_cos"].to_numpy()
            preds_test[col] = (np.rad2deg(np.arctan2(sin_p, cos_p)) + 360.0) % 360.0
        else:
            vals = np.maximum(0.0, y_pred_raw[col].to_numpy())  # Physical lower bound >= 0
            if col.strip().lower().startswith("rh"):
                vals = np.minimum(100.0, vals)  # Relative humidity <= 100%
            preds_test[col] = vals

    rows = []
    for col in targets:
        m = compute_metrics(Y_test[col].to_numpy(), preds_test[col].to_numpy(), target_name=col)
        m["Model"] = "LSTM"
        m["Target"] = col
        rows.append(m)

    metric_cols = ["MAE", "MSE", "RMSE", "R2", "MAPE", "Accuracy"]
    metrics_df = pd.DataFrame(rows)[["Model", "Target"] + metric_cols]
    print("\n=== RESIDUAL CNN-BiLSTM-ATTENTION METRICS (PER TARGET) ===")
    print(metrics_df.to_string(index=False))

    # Separate Pollutant vs Meteorology averages alongside overall mean
    pollutant_mask = ~metrics_df["Target"].str.lower().str.startswith(("rh", "ws", "wd"))
    poll_avg = metrics_df[pollutant_mask][metric_cols].mean(numeric_only=True).round(4).to_dict()
    poll_avg.update({"Model": "LSTM", "Target": "MEAN_POLLUTANTS_ONLY (8)"})

    all_avg = metrics_df[metric_cols].mean(numeric_only=True).round(4).to_dict()
    all_avg.update({"Model": "LSTM", "Target": "MEAN_ALL_FEATURES (11)"})

    print("\n=== SUMMARY AVERAGES ===")
    print(pd.DataFrame([poll_avg, all_avg])[["Model", "Target"] + metric_cols].to_string(index=False))

    metrics_df.to_csv(OUT_DIR / "metrics_lstm.csv", index=False)
    preds_test.to_csv(OUT_DIR / "preds_lstm.csv")


if __name__ == "__main__":
    run_lstm()