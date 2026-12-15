"""
01_build_features.py
Builds the nine-feature set used in the paper from the MITS csv
(columns: p_dep, p_gate, p_res, p_read, l, d, r, ts), following the
three-base-variable scheme of Siyam & Yuan [1]. The logical error rate l
is not used as an input.

Usage:
    python 01_build_features.py --in optimal_dataset.csv --out mits_features.csv
"""
import argparse
import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    p_data = df[["p_dep", "p_gate", "p_res"]].mean(axis=1)
    p_meas = df["p_read"]
    rounds = df["r"]

    eps = 1e-12
    p_eff = (p_data + p_meas) / 2
    threshold_dist = (p_eff - 0.01).abs()
    p_int = p_data * np.log(rounds + 1)
    sub_threshold = (p_eff < 0.01).astype(int)
    p_ratio = p_meas / (p_data + eps)
    rounds_normalized = np.log(rounds + 1)

    out = pd.DataFrame({
        "p_data": p_data,
        "p_meas": p_meas,
        "rounds": rounds,
        "p_eff": p_eff,
        "threshold_dist": threshold_dist,
        "p_int": p_int,
        "sub_threshold": sub_threshold,
        "p_ratio": p_ratio,
        "rounds_normalized": rounds_normalized,
        "d": df["d"],  # target label, 9 classes: 3,5,7,...,19
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True, help="raw optimal_dataset.csv path")
    ap.add_argument("--out", dest="outfile", default="mits_features.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.infile)
    print(f"Loaded raw data: {df.shape}")
    assert df.shape[0] == 1409, f"Expected 1409 rows, got {df.shape[0]} — check input file"

    feat = build_features(df)
    feat.to_csv(args.outfile, index=False)
    print(f"Wrote {args.outfile}: {feat.shape}")
    print(feat["d"].value_counts().sort_index())
    print("\nSANITY CHECK — sub_threshold should be 1 for ALL rows per paper (all MITS "
          "configs satisfy p_eff < p_th=0.01):")
    print(feat["sub_threshold"].value_counts())


if __name__ == "__main__":
    main()
