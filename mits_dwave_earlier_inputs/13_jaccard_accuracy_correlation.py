"""
13_jaccard_accuracy_correlation.py

Zero-cost analysis (NO new D-Wave calls): using the already-saved
stability_plain.json / stability_cqm.json from Step 2 (30-repeat runs,
fold 0), tests whether structurally more "typical"/reproducible rule
selections are also higher-accuracy.

Framing: for each individual run i, compute its mean pairwise Jaccard
similarity to all OTHER runs in the same formulation (how "typical" that
particular selected subset is relative to the rest of the repeats), then
correlate that against the run's own downstream test accuracy. This
directly tests: "are the most reproducible selections also the highest
performing?" -- computed from real data, not assumed.

Usage:
    python 13_jaccard_accuracy_correlation.py \\
        --plain_json stability_plain.json --cqm_json stability_cqm.json \\
        --out_dir jaccard_accuracy
"""
import argparse
import json
import os
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "figure.dpi": 300, "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def per_run_mean_jaccard(runs):
    """For each run, mean Jaccard similarity to all OTHER runs (leave-one-out)."""
    n = len(runs)
    out = []
    for i in range(n):
        sims = [jaccard(runs[i], runs[j]) for j in range(n) if j != i]
        out.append(np.mean(sims))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plain_json", default="stability_plain.json")
    ap.add_argument("--cqm_json", default="stability_cqm.json")
    ap.add_argument("--out_dir", default="jaccard_accuracy")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.plain_json) as f:
        plain = json.load(f)["plain_qubo"]
    with open(args.cqm_json) as f:
        cqm = json.load(f)["cqm"]

    plain_accs = np.array(plain["accs"])
    plain_runs = plain["runs"]
    plain_typicality = per_run_mean_jaccard(plain_runs)

    cqm_accs = np.array(cqm["accs"])
    cqm_runs = cqm["runs"]
    cqm_typicality = per_run_mean_jaccard(cqm_runs)

    print(f"Plain-QUBO: n={len(plain_accs)} runs")
    print(f"CQM:        n={len(cqm_accs)} runs")

    # Correlation within each formulation
    for name, typ, acc in [("Plain-QUBO", plain_typicality, plain_accs),
                             ("CQM", cqm_typicality, cqm_accs)]:
        if len(set(typ)) < 2:
            print(f"\n{name}: typicality has no variance (all runs identical or "
                  f"all pairwise-disjoint) -- correlation undefined.")
            continue
        r, p = stats.pearsonr(typ, acc)
        print(f"\n{name}: Pearson r = {r:.3f}, p = {p:.3f}  "
              f"(typicality range [{typ.min():.3f}, {typ.max():.3f}])")
        if p < 0.05:
            direction = "positive" if r > 0 else "negative"
            print(f"  --> SIGNIFICANT {direction} correlation")
        else:
            print(f"  --> not significant at n={len(acc)}")

    # Combined correlation (pooling both formulations)
    all_typ = np.concatenate([plain_typicality, cqm_typicality])
    all_acc = np.concatenate([plain_accs, cqm_accs])
    r_all, p_all = stats.pearsonr(all_typ, all_acc)
    print(f"\nPooled (both formulations, n={len(all_acc)}): Pearson r = {r_all:.3f}, p = {p_all:.3f}")

    # Scatter plot
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.scatter(plain_typicality, plain_accs, s=28, color="#e67e22", alpha=0.75,
               label=f"Plain-QUBO (r={stats.pearsonr(plain_typicality, plain_accs)[0]:.2f})",
               edgecolor="black", linewidth=0.4)
    ax.scatter(cqm_typicality, cqm_accs, s=28, color="#27ae60", alpha=0.75,
               label=f"CQM (r={stats.pearsonr(cqm_typicality, cqm_accs)[0]:.2f})",
               edgecolor="black", linewidth=0.4)
    ax.set_xlabel("Mean pairwise Jaccard similarity to other runs\n(higher = more \"typical\"/reproducible selection)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Rule-Selection Reproducibility vs. Accuracy\n(fold 0, n=30 repeats per formulation)", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(args.out_dir, f"jaccard_vs_accuracy.{ext}"), bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(args.out_dir, "correlation_results.json"), "w") as f:
        json.dump({
            "plain_qubo": {"typicality": plain_typicality.tolist(), "accs": plain_accs.tolist()},
            "cqm": {"typicality": cqm_typicality.tolist(), "accs": cqm_accs.tolist()},
            "pooled_r": float(r_all), "pooled_p": float(p_all),
        }, f, indent=2)

    print(f"\nSaved scatter plot and correlation_results.json to {args.out_dir}/")
    print("\nIMPORTANT: report whatever correlation sign/significance actually came out")
    print("above -- do not assume a positive CQM-cluster-high-accuracy pattern until")
    print("you've read these real numbers. If not significant, that's still a valid,")
    print("reportable (null) result.")


if __name__ == "__main__":
    main()
