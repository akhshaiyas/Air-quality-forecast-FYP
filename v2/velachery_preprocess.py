from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

try:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    DATA_DIR = Path(r"F:\4thyear\FYP\dataset")
except ImportError:
    DATA_DIR = Path(r"F:\4thyear\FYP\dataset")

TIMESTAMP_COL = "Timestamp"
STATION_KEYWORD = "velachery"
TRAIN_RATIO = 0.80

NA_VALUES = ["NA", "NaN", "None", "null", "NULL", "-", "", " ", "nan", "None"]

# Kept AT (temperature), RF (rainfall), SR (solar radiation), and BP (pressure)
DROP_COL_PATTERNS = [
    r"^xylene$",
    r"^mp[-\s]?xylene$",
    r"^o[-\s]?xylene$",
    r"^tot[-\s]?rf$",
    r"^vws$",
    r"^benzene$",
    r"^eth[-\s]?benzene$",
    r"^toluene$",
    r"^so2$",
]


def should_drop_column(col_name: str) -> bool:
    base_name = re.sub(r"\s*\(.*?\)\s*$", "", str(col_name)).strip().lower()
    return any(re.match(pat, base_name) for pat in DROP_COL_PATTERNS)


def clean_station_name(raw_name: str) -> str:
    s = re.sub(r"^Raw_Data_\d+_site_\d+_", "", str(raw_name), flags=re.IGNORECASE)
    s = re.sub(r"_15M$", "", s, flags=re.IGNORECASE)
    board = ""
    if "_cpcb" in s.lower():
        board = " (CPCB)"
        s = re.sub(r"_chennai_cpcb|_cpcb", "", s, flags=re.IGNORECASE)
    elif "_tnpcb" in s.lower():
        board = " (TNPCB)"
        s = re.sub(r"_chennai_tnpcb|_tnpcb", "", s, flags=re.IGNORECASE)
    return s.replace("_", " ").strip().title() + board


def normalize_col_name(col: str) -> str:
    c = str(col).strip()
    replacements = [
        ("Âµ", "µ"), ("Â³", "³"), ("Â°", "°"),
        ("碌", "µ"), ("鲁", "³"), ("掳", "°"),
        ("ç¢\x8c", "µ"), ("é²\x81", "³"),
        ("ç¢", "µ"), ("é²", "³"),
    ]
    for bad, good in replacements:
        c = c.replace(bad, good)
    c = re.sub(r"\s+", " ", c)
    return c


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, target_name: str = "") -> dict:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) == 0:
        return {"MAE": np.nan, "MSE": np.nan, "RMSE": np.nan, "R2": np.nan, "MAPE": np.nan, "Accuracy": np.nan}

    is_wind_dir = bool(re.search(r"\bwd\b|wind\s*dir", str(target_name).lower()))

    if is_wind_dir:
        yt_mod = np.mod(yt, 360.0)
        yp_mod = np.mod(yp, 360.0)
        diff = np.abs(((yt_mod - yp_mod + 180.0) % 360.0) - 180.0)

        mae = np.mean(diff)
        mse = np.mean(diff ** 2)
        rmse = np.sqrt(mse)

        rad_true = np.deg2rad(yt_mod)
        mean_angle = (np.rad2deg(np.arctan2(np.mean(np.sin(rad_true)), np.mean(np.cos(rad_true)))) + 360.0) % 360.0
        tot_diff = np.abs(((yt_mod - mean_angle + 180.0) % 360.0) - 180.0)
        ss_tot = np.sum(tot_diff ** 2)
        r2 = 1.0 - (np.sum(diff ** 2) / ss_tot) if ss_tot > 0 else np.nan

        mape = np.mean(diff / 180.0) * 100.0
        accuracy = max(0.0, 100.0 - mape)
    else:
        mae = mean_absolute_error(yt, yp)
        mse = mean_squared_error(yt, yp)
        rmse = np.sqrt(mse)
        r2 = r2_score(yt, yp) if np.std(yt) > 0 else np.nan

        denom_mask = np.abs(yt) >= 1e-2
        if np.any(denom_mask):
            mape = np.mean(np.abs((yt[denom_mask] - yp[denom_mask]) / yt[denom_mask])) * 100.0
            accuracy = max(0.0, 100.0 - mape)
        else:
            mape = np.nan
            accuracy = np.nan

    return {
        "MAE": round(float(mae), 4),
        "MSE": round(float(mse), 4),
        "RMSE": round(float(rmse), 4),
        "R2": round(float(r2), 4) if pd.notna(r2) else np.nan,
        "MAPE": round(float(mape), 4) if pd.notna(mape) else np.nan,
        "Accuracy": round(float(accuracy), 4) if pd.notna(accuracy) else np.nan,
    }


def load_and_preprocess_velachery(data_dir: Path = DATA_DIR):
    files = sorted([p for p in data_dir.iterdir() if p.suffix.lower() in {".csv", ".xlsx", ".xls"}])
    if not files:
        raise FileNotFoundError(f"No CSV/XLSX files found in {data_dir}")

    frames = []
    for f in files:
        if "imd_" in f.name.lower() or "open-meteo" in f.name.lower():
            continue

        df_temp = (
            pd.read_csv(f, na_values=NA_VALUES, encoding="latin1", low_memory=False)
            if f.suffix.lower() == ".csv"
            else pd.read_excel(f, na_values=NA_VALUES)
        )
        df_temp = df_temp.dropna(how="all").dropna(axis=1, how="all")
        df_temp.columns = [normalize_col_name(c) for c in df_temp.columns]

        raw_st = f.stem if "Station" not in df_temp.columns else str(df_temp["Station"].dropna().iloc[0])
        clean_st = clean_station_name(raw_st)
        if STATION_KEYWORD in clean_st.lower() or STATION_KEYWORD in f.stem.lower():
            df_temp["Station"] = clean_st
            frames.append(df_temp)

    if not frames:
        raise ValueError(f"No files matching '{STATION_KEYWORD}' found in {data_dir}")

    df = pd.concat(frames, ignore_index=True)
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce", dayfirst=True, format="mixed")
    df = df.dropna(subset=[TIMESTAMP_COL]).sort_values(TIMESTAMP_COL).drop_duplicates(subset=[TIMESTAMP_COL], keep="last")
    df = df.set_index(TIMESTAMP_COL)

    # Identify numeric feature columns (keeping AT, RF, SR, BP from original dataset)
    dropped_cols = [c for c in df.columns if c != "Station" and should_drop_column(c)]
    candidate_cols = [c for c in df.columns if c != "Station" and not should_drop_column(c)]

    if dropped_cols:
        print(f"Dropped unwanted columns ({len(dropped_cols)}): {dropped_cols}")

    for col in candidate_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    numeric_cols = [c for c in candidate_cols if df[c].notna().any()]

    # Reindex to regular 15-minute intervals across all combined years
    full_idx = pd.date_range(start=df.index.min(), end=df.index.max(), freq="15min")
    df = df[numeric_cols].reindex(full_idx)
    df.index.name = TIMESTAMP_COL

    # Handle Wind Direction circular interpolation if present
    wd_cols = [c for c in numeric_cols if re.search(r"\bwd\b|wind\s*dir", c.lower())]
    other_cols = [c for c in numeric_cols if c not in wd_cols]

    for c in other_cols:
        df[c] = df[c].interpolate(method="time", limit_direction="both")

    for wdc in wd_cols:
        rad = np.deg2rad(df[wdc])
        sin_interp = np.sin(rad).interpolate(method="time", limit_direction="both")
        cos_interp = np.cos(rad).interpolate(method="time", limit_direction="both")
        df[wdc] = (np.rad2deg(np.arctan2(sin_interp, cos_interp)) + 360.0) % 360.0

    # Input-only meteorological columns: AT (temp), RF (rainfall), SR (solar), BP (pressure), RH (humidity)
    # Used ONLY for training (X lags), NOT as targets (Y)
    input_only_patterns = (r"^at$", r"^rf$", r"^sr$", r"^bp$", r"^rh$")
    input_only_cols = [
        c for c in numeric_cols
        if any(re.match(pat, re.sub(r"\s*\(.*?\)\s*$", "", c).strip().lower()) for pat in input_only_patterns)
    ]
    target_cols = [c for c in numeric_cols if c not in input_only_cols]

    # Add calendar features
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)

    # Shifted WD sine/cosine (lag1) to prevent data leakage
    wd_cyc_cols = []
    if wd_cols:
        wd_rad = np.deg2rad(df[wd_cols[0]])
        df["wd_sin_lag1"] = np.sin(wd_rad).shift(1)
        df["wd_cos_lag1"] = np.cos(wd_rad).shift(1)
        wd_cyc_cols = ["wd_sin_lag1", "wd_cos_lag1"]

    # Build lagged predictors for ALL numeric features (targets + AT, RF, SR)
    lags = [1, 2, 4, 8, 16, 24]
    lag_dict = {}
    for col in numeric_cols:
        for lag in lags:
            lag_dict[f"{col}_lag{lag}"] = df[col].shift(lag)

    base_feat_cols = ["hour", "dayofweek", "month", "hour_sin", "hour_cos", "month_sin", "month_cos"] + wd_cyc_cols
    feat_df = pd.concat([
        df[base_feat_cols],
        pd.DataFrame(lag_dict, index=df.index),
    ], axis=1)

    model_df = pd.concat([df[target_cols], feat_df], axis=1).dropna()
    X = model_df[feat_df.columns]
    Y = model_df[target_cols]

    split_idx = int(len(model_df) * TRAIN_RATIO)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    Y_train, Y_test = Y.iloc[:split_idx], Y.iloc[split_idx:]

    print(f"Velachery combined rows after 15-min grid & interpolation: {len(df)} | Supervised rows: {len(model_df)}")
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Input-only features kept in X ({len(input_only_cols)}): {input_only_cols}")
    print(f"Target features in Y ({len(target_cols)}): {target_cols}\n")

    return X_train, X_test, Y_train, Y_test, target_cols


if __name__ == "__main__":
    print("\nStarting Velachery preprocessing (using original AT, RF, SR as X-only inputs)...")

    try:
        X_train, X_test, Y_train, Y_test, target_cols = load_and_preprocess_velachery()

        print("\n========== PREPROCESSING SUMMARY ==========")
        print("X_train shape:", X_train.shape)
        print("X_test shape:", X_test.shape)
        print("Y_train shape:", Y_train.shape)
        print("Y_test shape:", Y_test.shape)

        print("\nTarget columns:")
        print(target_cols)

        # Save processed datasets
        output_dir = Path("processed_data")
        output_dir.mkdir(exist_ok=True)

        X_train.to_csv(output_dir / "velachery_X_train.csv")
        X_test.to_csv(output_dir / "velachery_X_test.csv")
        Y_train.to_csv(output_dir / "velachery_Y_train.csv")
        Y_test.to_csv(output_dir / "velachery_Y_test.csv")

        print("\nProcessed datasets saved successfully!")
        print("Output folder:", output_dir.resolve())

    except Exception as e:
        print(f"\nPREPROCESSING ERROR: {e}")
        raise
