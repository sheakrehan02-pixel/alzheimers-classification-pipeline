"""
Label audit: is there a simple rule behind the synthetic diagnosis column?

The search only sees the training split. The rule it finds is then scored
once on the held-out test split, next to a random forest on the same rows.

Rule family (chosen because clinicians screen this way: count warning signs,
then require a low MMSE):

    signs = (FunctionalAssessment < f) + (ADL < a) + MemoryComplaints + BehavioralProblems
    predict 1 when signs >= k and MMSE < m

Run:  python src/label_audit.py
"""

import argparse
import itertools
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

RULE_FEATURES = ["FunctionalAssessment", "ADL", "MMSE", "MemoryComplaints", "BehavioralProblems"]


def count_signs(df, f_cut=5.0, a_cut=5.0):
    """Number of warning signs (0-4) in each row."""
    return (
        (df["FunctionalAssessment"] < f_cut).astype(int)
        + (df["ADL"] < a_cut).astype(int)
        + df["MemoryComplaints"].astype(int)
        + df["BehavioralProblems"].astype(int)
    )


def apply_rule(df, f_cut=5.0, a_cut=5.0, m_cut=24.0, k=2):
    return ((count_signs(df, f_cut, a_cut) >= k) & (df["MMSE"] < m_cut)).astype(int)


def search_rule(train, target="diagnosis"):
    """Grid search over cut-offs. Ties keep the first (smallest) cut-offs."""
    best = None
    y = train[target].to_numpy()
    for f, a, m, k in itertools.product(
        np.arange(3, 7.01, 0.5), np.arange(3, 7.01, 0.5), range(18, 29), (1, 2, 3)
    ):
        acc = float((apply_rule(train, f, a, m, k).to_numpy() == y).mean())
        if best is None or acc > best["train_accuracy"]:
            best = dict(f_cut=float(f), a_cut=float(a), m_cut=float(m), k=int(k), train_accuracy=acc)
    return best


def wilson(successes, n, z=1.96):
    p = successes / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(c - h), float(c + h)


def audit(df, seed=42, target="diagnosis"):
    # Same 80/20 stratified split and seed as the main pipeline.
    train, test = train_test_split(df, test_size=0.2, random_state=seed, stratify=df[target])
    rule = search_rule(train, target)
    cuts = {key: rule[key] for key in ("f_cut", "a_cut", "m_cut", "k")}

    features = [c for c in df.columns if c != target]
    forest = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=-1
    ).fit(train[features], train[target])
    rule_ok = apply_rule(test, **cuts) == test[target]
    forest_ok = forest.predict(test[features]) == test[target]

    # Are the rows that break the rule predictable from anything in the table?
    broken = (apply_rule(df, **cuts) != df[target]).astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(
        RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=seed, n_jobs=-1),
        df[features], broken, cv=cv, method="predict_proba",
    )[:, 1]
    rng = np.random.default_rng(seed)
    b = broken.to_numpy()
    boot = []
    for _ in range(1000):
        i = rng.integers(0, len(b), len(b))
        boot.append(roc_auc_score(b[i], p[i]))

    return {
        "rule": cuts,
        "n_train": len(train),
        "n_test": len(test),
        "rule_train_accuracy": rule["train_accuracy"],
        "rule_test_accuracy": float(rule_ok.mean()),
        "rule_test_accuracy_ci95": wilson(int(rule_ok.sum()), len(test)),
        "forest_test_accuracy": float(np.mean(forest_ok)),
        "rows_breaking_rule": int(b.sum()),
        "share_breaking_rule": float(b.mean()),
        "share_breaking_when_rule_says_0": float(b[(apply_rule(df, **cuts) == 0).to_numpy()].mean()),
        "share_breaking_when_rule_says_1": float(b[(apply_rule(df, **cuts) == 1).to_numpy()].mean()),
        "auc_predicting_broken_rows": float(roc_auc_score(b, p)),
        "auc_predicting_broken_rows_ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
    }


def plot(df, result, path, target="diagnosis"):
    r = result["rule"]
    signs = count_signs(df, r["f_cut"], r["a_cut"])
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for low, color, shift, label in (
        (True, "#b3402a", -0.09, f"MMSE below {r['m_cut']:g}"),
        (False, "#3d5a80", 0.09, f"MMSE {r['m_cut']:g} or higher"),
    ):
        part = df[(df["MMSE"] < r["m_cut"]) == low]
        g = part.groupby(signs.loc[part.index])[target].agg(["size", "sum"])
        lo, hi = map(np.array, zip(*[wilson(int(a), int(n)) for a, n in zip(g["sum"], g["size"])]))
        m = 100 * (g["sum"] / g["size"]).to_numpy()
        x = g.index.to_numpy() + shift
        ax.errorbar(x, m, yerr=[np.clip(m - 100 * lo, 0, None), np.clip(100 * hi - m, 0, None)], color=color,
                    marker="o", ms=7, lw=0, elinewidth=1.6, capsize=3, label=label)
        for xi, v, n in zip(x, m, g["size"]):
            ax.annotate(f"n={n}", (xi, v), textcoords="offset points", xytext=(-8 if low else 8, -3),
                        ha="right" if low else "left", fontsize=8.5, color=color)
    ax.set(xlabel="Warning signs present (out of 4)", ylabel="Rows labeled Alzheimer's (%)", ylim=(-4, 108), xticks=range(5), xlim=(-0.6, 4.6))
    ax.set_title("The label switches on at two signs plus a low MMSE", loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.6))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Search for a simple rule behind the synthetic label")
    ap.add_argument("--data-path", default="data/alzheimers_disease_data_adapted.csv")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    df = pd.read_csv(args.data_path)
    result = audit(df, args.seed)
    os.makedirs(args.results_dir, exist_ok=True)
    with open(os.path.join(args.results_dir, "label_audit.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    plot(df, result, os.path.join(args.results_dir, "label_audit.png"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
