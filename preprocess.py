"""
preprocess.py - CIC-IDS2017 preprocessing for the Adaptive IDS (MLP + Fuzzy ARTMAP).

Usage (from the project folder):
    .venv\\Scripts\\python preprocess.py            # reads ./data
    .venv\\Scripts\\python preprocess.py some_dir   # reads another folder

Output (folder ./processed):
    data.npz       - all arrays, scaled to 0-1
    meta.json      - class names, feature names, split sizes
    scaler.joblib  - the fitted MinMaxScaler (needed for the Traffic Analysis upload page)
"""
import glob
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# ----------------------------- settings ---------------------------------
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT_DIR = "processed"
SEED = 42

MAX_TRAIN_PER_CLASS = 20000   # caps the huge Benign/DoS classes so ART trains fast
PORTSCAN_ADAPT_POOL = 500     # labelled PortScan records reserved for the adaptive-learning stage
DROP_DEST_PORT = True         # Destination Port can act as a shortcut; set False to keep it
LOG_TRANSFORM = True          # signed log1p before scaling; tames heavy-tailed flow features

# Columns that identify a flow rather than describe its behaviour
ID_COLS = ["Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP",
           "Timestamp", "Source Port", "Src Port"]

# Known classes (trained on) -> grouped labels. PortScan stays unseen until later.
KNOWN_MAP = {
    "BENIGN": "Benign",
    "FTP-Patator": "BruteForce", "SSH-Patator": "BruteForce",
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS", "DoS Slowhttptest": "DoS",
}
KNOWN_CLASSES = ["Benign", "BruteForce", "DoS"]
UNSEEN_CLASS = "PortScan"


# ----------------------------- helpers ----------------------------------
def find_file(keyword):
    files = [f for f in glob.glob(os.path.join(DATA_DIR, "*.csv"))
             if keyword.lower() in os.path.basename(f).lower()]
    if not files:
        sys.exit(f"No CSV containing '{keyword}' found in '{DATA_DIR}'.")
    return files[0]


def load_and_clean(path):
    """Load one CSV and clean it. Prints before/after counts."""
    print(f"\n=== {os.path.basename(path)} ===")
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    n0 = len(df)
    print(f"  raw rows:                  {n0:>9,}")

    # duplicated column names appear as 'Fwd Header Length.1' - drop them
    df = df.loc[:, ~df.columns.str.endswith(".1")]

    drop = [c for c in ID_COLS if c in df.columns]
    if DROP_DEST_PORT and "Destination Port" in df.columns:
        drop.append("Destination Port")
    df = df.drop(columns=drop)
    print(f"  identifier columns dropped: {drop}")

    df["Label"] = df["Label"].astype(str).str.strip()
    feats = [c for c in df.columns if c != "Label"]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")

    n_inf = int(np.isinf(df[feats].to_numpy(dtype="float64")).sum())
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
    n_nan = int(df[feats].isna().any(axis=1).sum())
    df = df.dropna()
    print(f"  inf values replaced:       {n_inf:>9,}")
    print(f"  rows dropped (missing/inf):{n_nan:>9,}")

    n1 = len(df)
    df = df.drop_duplicates()
    print(f"  duplicate rows removed:    {n1 - len(df):>9,}")
    print(f"  clean rows:                {len(df):>9,}")

    df[feats] = df[feats].astype("float32")
    return df


def cap_per_class(df, label_col, n, seed=SEED):
    parts = [g.sample(min(len(g), n), random_state=seed) for _, g in df.groupby(label_col)]
    return pd.concat(parts)


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def show_counts(title, labels):
    print(f"  {title}: " + ", ".join(f"{k}={v:,}" for k, v in pd.Series(labels).value_counts().items()))


# ----------------------------- main -------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- 1. load + clean --------------------------------------------------
    tue = load_and_clean(find_file("tuesday"))
    wed = load_and_clean(find_file("wednesday"))
    fri = load_and_clean(find_file("portscan"))

    # ---- 2. known traffic: group labels, drop rare/unmapped ---------------
    known = pd.concat([tue, wed], ignore_index=True)
    known = known.drop_duplicates()  # same flow can appear across days
    unmapped = ~known["Label"].isin(KNOWN_MAP)
    print(f"\nKnown data: dropping {int(unmapped.sum())} rows of unused classes "
          f"({sorted(known.loc[unmapped, 'Label'].unique())})")
    known = known[~unmapped].copy()
    known["Label"] = known["Label"].map(KNOWN_MAP)
    show_counts("known classes (clean)", known["Label"])

    # ---- 3. split known data 70 / 15 / 15 (stratified) --------------------
    train, temp = train_test_split(known, test_size=0.30, stratify=known["Label"], random_state=SEED)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp["Label"], random_state=SEED)
    show_counts("train (before cap)", train["Label"])
    train = cap_per_class(train, "Label", MAX_TRAIN_PER_CLASS)
    show_counts("train (after cap) ", train["Label"])
    show_counts("validation        ", val["Label"])
    show_counts("test              ", test["Label"])

    # ---- 4. Friday: PortScan (unseen) and Friday benign -------------------
    ps = fri[fri["Label"] == UNSEEN_CLASS].sample(frac=1, random_state=SEED)
    ps_adapt, ps_test = ps.iloc[:PORTSCAN_ADAPT_POOL], ps.iloc[PORTSCAN_ADAPT_POOL:]
    fri_benign = fri[fri["Label"] == "BENIGN"]
    fri_benign = fri_benign.sample(min(len(fri_benign), 20000), random_state=SEED)
    print(f"\nPortScan: adapt pool={len(ps_adapt):,}, test={len(ps_test):,}; "
          f"Friday benign (shifted-day false-positive check)={len(fri_benign):,}")

    # ---- 5. features: drop constants (train only), transform, scale -------
    feats = [c for c in train.columns if c != "Label"]
    const = [c for c in feats if train[c].nunique() <= 1]
    feats = [c for c in feats if c not in const]
    print(f"\nConstant columns dropped (train only): {len(const)} -> {const}")
    print(f"Final feature count: {len(feats)}")

    def prep(df):
        x = df[feats].to_numpy(dtype="float64")
        return signed_log(x) if LOG_TRANSFORM else x

    scaler = MinMaxScaler(feature_range=(0, 1))
    X_train = scaler.fit_transform(prep(train))            # fit on TRAIN only
    transform = lambda df: np.clip(scaler.transform(prep(df)), 0, 1).astype("float32")

    class_idx = {c: i for i, c in enumerate(KNOWN_CLASSES)}
    y = lambda df: df["Label"].map(class_idx).to_numpy(dtype="int8")

    arrays = dict(
        X_train=X_train.astype("float32"), y_train=y(train),
        X_val=transform(val), y_val=y(val),
        X_test=transform(test), y_test=y(test),
        X_ps_adapt=transform(ps_adapt),
        X_ps_test=transform(ps_test),
        X_fri_benign=transform(fri_benign),
    )
    np.savez_compressed(os.path.join(OUT_DIR, "data.npz"), **arrays)
    joblib.dump({"scaler": scaler, "features": feats, "log": LOG_TRANSFORM},
                os.path.join(OUT_DIR, "scaler.joblib"))
    meta = {
        "known_classes": KNOWN_CLASSES, "unseen_class": UNSEEN_CLASS,
        "features": feats, "log_transform": LOG_TRANSFORM,
        "sizes": {k: int(v.shape[0]) for k, v in arrays.items()},
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n=== Saved to ./processed ===")
    for k, v in arrays.items():
        extra = f"  range [{v.min():.2f}, {v.max():.2f}]" if k.startswith("X_") else ""
        print(f"  {k:<13}{str(v.shape):<16}{extra}")
    print("Done.")


if __name__ == "__main__":
    main()