"""
01b_build_features_nor.py
Builds the five input features used in the paper from the MITS csv
(columns: p_dep, p_gate, p_res, p_read, l, d, r, ts):
log10 of the four physical error rates and log10 of the logical error rate l.
The rounds value r is not used as an input. A noise-configuration group id is
saved for grouped cross-validation.

Usage:
    python 01b_build_features_nor.py --in optimal_dataset.csv --out mits_features_v2.csv
"""
import argparse
import numpy as np
import pandas as pd

RAW = ["p_dep", "p_gate", "p_res", "p_read"]

def build_features(df):
    out = pd.DataFrame({f"log_{c}": np.log10(df[c]) for c in RAW})
    out["log_l"] = np.log10(df["l"])
    out["group"] = df.groupby(RAW).ngroup()
    out["d"] = df["d"]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True)
    ap.add_argument("--out", dest="outfile", default="mits_features_v2.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.infile)
    assert df.shape[0] == 1409, f"expected 1409 rows, got {df.shape[0]}"
    feat = build_features(df)
    feat.to_csv(a.outfile, index=False)
    X = feat.drop(columns=["group", "d"])
    print("wrote", a.outfile, feat.shape)
    print("features:", list(X.columns))
    print("duplicate feature rows:", int(X.duplicated(keep=False).sum()))
    print("noise configs:", feat["group"].nunique())
    print(feat["d"].value_counts().sort_index().to_string())

if __name__ == "__main__":
    main()
