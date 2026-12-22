"""
Can handwriting separate people with Alzheimer's from healthy people, and how
much of that is simply taking longer?

Data: DARWIN, 174 real participants, 25 tasks, 18 measurements per task.

Five questions, all scored with 5-fold cross-validation repeated 10 times:

1. How well does one number do: the average log time per task?
2. How much do all 450 measurements add?
3. What is left if every timing column is removed?
4. What does choosing features before splitting do to the score?
5. What happens with shuffled labels, where the honest answer is 50%?

Run:  python src/handwriting.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "darwin_handwriting.csv"
TASKS = range(1, 26)


def load(path=DATA):
    d = pd.read_csv(path)
    y = (d["class"] == "P").astype(int).to_numpy()
    return d.drop(columns=["ID", "class"]), y


def signed_log(X):
    """Compress long tails (one task time runs to 2.6 hours) but keep the sign."""
    return np.sign(X) * np.log1p(X.abs())


def stopwatch(X):
    """One number per person: mean log time over the 25 tasks."""
    return np.log(X[[f"total_time{i}" for i in TASKS]]).mean(axis=1).to_frame("mean_log_time")


def drop_time(X):
    return X.drop(columns=[c for c in X if "time" in c])


def logistic(C):
    return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def forest():
    return RandomForestClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=0)


def cross_validate(X, y, make, repeats=10, seed=0):
    """Out-of-fold probabilities, one row per repeat. Everything is refitted inside each fold."""
    P = np.zeros((repeats, len(y)))
    for r in range(repeats):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(X, y):
            P[r, b] = make().fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
    return P


def bootstrap(y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return [i for i in rng.integers(0, len(y), (n, len(y))) if 0 < y[i].sum() < len(y)]


def summarize(y, P, draws):
    """Mean over repeats, with a 95% interval from resampling people."""
    p = P.mean(0)
    lo, hi = np.percentile([roc_auc_score(y[i], p[i]) for i in draws], [2.5, 97.5])
    return {"auc": float(np.mean([roc_auc_score(y, q) for q in P])), "auc_low": float(lo), "auc_high": float(hi),
            "accuracy": float(np.mean([accuracy_score(y, q > 0.5) for q in P]))}


def selection_test(X, y, k=20, repeats=10):
    """Accuracy when the best k features are chosen inside each fold or, wrongly, on everyone first."""
    L = signed_log(X)

    def honest():
        return make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), LogisticRegression(C=0.1, max_iter=5000))

    def score(XX, make):
        return float(np.mean([accuracy_score(y, q > 0.5) for q in cross_validate(XX, y, make, repeats)]))

    peeked = L.loc[:, SelectKBest(f_classif, k=k).fit(L, y).get_support()]
    return {"chosen_inside_folds": score(L, honest), "chosen_on_everyone_first": score(peeked, logistic(0.1))}


def run():
    X, y = load()
    L, draws = signed_log(X), bootstrap(y)
    setups = {
        "Stopwatch, 1 number": (stopwatch(X), logistic(1.0)),
        "25 task times": (signed_log(X[[f"total_time{i}" for i in TASKS]]), logistic(0.05)),
        "All 450, logistic regression": (L, logistic(0.003)),
        "All 450, random forest": (X, forest),
        "No timing (375), random forest": (drop_time(X), forest),
    }
    P = {k: cross_validate(a, y, m) for k, (a, m) in setups.items()}
    out = {"people": len(y), "with_alzheimers": int(y.sum()), "models": {k: summarize(y, p, draws) for k, p in P.items()}}
    s, f = P["Stopwatch, 1 number"].mean(0), P["All 450, random forest"].mean(0)
    diff = [roc_auc_score(y[i], f[i]) - roc_auc_score(y[i], s[i]) for i in draws]
    out["forest_minus_stopwatch_auc"] = [float(np.mean(diff)), *map(float, np.percentile(diff, [2.5, 97.5]))]
    t = np.exp(stopwatch(X)["mean_log_time"]) / 1000
    out["typical_seconds_per_task"] = {"alzheimers": float(t[y == 1].median()), "healthy": float(t[y == 0].median())}
    out["feature_selection"] = {"real_labels": selection_test(X, y)}
    rng = np.random.default_rng(1)
    shuffled = [selection_test(X, rng.permutation(y), repeats=2) for _ in range(20)]
    out["feature_selection"]["shuffled_labels"] = {k: float(np.mean([r[k] for r in shuffled])) for k in shuffled[0]}
    out["feature_selection"]["shuffled_max"] = {k: float(np.max([r[k] for r in shuffled])) for k in shuffled[0]}
    return out


def plot(r, path=ROOT / "results" / "handwriting.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    m = r["models"]
    names = list(m)[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    for i, n in enumerate(names):
        v = m[n]
        c = "#a63d2f" if n.startswith("Stopwatch") else "#2f4858"
        ax.plot([v["auc_low"], v["auc_high"]], [i, i], color=c, lw=2)
        ax.plot(v["auc"], i, "o" if not n.startswith("Stopwatch") else "D", color=c, ms=6)
        ax.text(1.005, i, f"{v['auc']:.2f}", va="center", color=c)
    ax.set_yticks(range(len(names)), names)
    ax.set(xlim=(0.8, 1.0), ylim=(-0.5, len(names) - 0.5), xlabel="Area under the ROC curve (0.5 = guessing, 1 = perfect), with 95% interval")
    ax.set_title("One stopwatch number gets most of the way to a 450-feature model", loc="left", fontsize=10)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    result = run()
    (ROOT / "results" / "handwriting.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result)
    print(json.dumps(result, indent=2))
