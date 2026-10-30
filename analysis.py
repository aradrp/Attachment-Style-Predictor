"""Extra evaluation of ECR-Lite (run after / independently of train.py).

    python analysis.py            # ~4-5 minutes, writes reports/analysis.json + figures

What it adds on top of train.py
  1. 5-fold cross-validation of the fixed-length test (mean +- sd) and item-selection stability
  2. a random-item baseline (does choosing items matter?)
  3. continuous-score quality (R^2, MAE) of the 12-item test
  4. error analysis: accuracy as a function of distance to the cut-offs
  5. probability calibration (Brier score, ECE, reliability diagram)
  6. subgroup accuracy (gender, age, country)
  7. adaptive test (CAT) vs fixed-length test at equal average length
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import KFold

import cat
from model import ANXIETY, AVOID, CLASSES, ITEMS, ThresholdModel, to_label
from train import SEED, greedy_select, load, select_items, split

KS = [4, 6, 8, 10, 12, 18]
CONFIDENCES = [0.8, 0.85, 0.9, 0.95, 0.98]
K = 12
rng = np.random.default_rng(SEED)
out = {}


def acc(y, p):
    return float((np.asarray(y) == np.asarray(p)).mean())


def brier(y, proba):
    return float(((proba - np.eye(4)[y]) ** 2).sum(1).mean())


def ece(y, proba, bins=10):
    conf, pred = proba.max(1), proba.argmax(1)
    edges = np.linspace(0.25, 1.0, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def reliability(y, proba, bins=8):
    conf, pred = proba.max(1), proba.argmax(1)
    edges = np.linspace(0.25, 1.0, bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 30:
            xs.append(conf[m].mean()); ys.append((pred[m] == y[m]).mean()); ns.append(int(m.sum()))
    return xs, ys, ns


df = load()
X, anx, avo, y, tr, te, med_a, med_v = split(df)
Xtr, Xte = X.iloc[tr], X.iloc[te]

# ---------------------------------------------------------------- 1. cross-validation
print("[1] 5-fold CV ...")
cv = {k: [] for k in KS}
picked = {q: 0 for q in ITEMS}
for f_tr, f_te in KFold(5, shuffle=True, random_state=SEED).split(X):
    ma, mv = float(np.median(anx[f_tr])), float(np.median(avo[f_tr]))
    yy = to_label(anx, avo, ma, mv)
    a_order = greedy_select(X.iloc[f_tr], anx[f_tr], ANXIETY, max(KS) // 2)
    v_order = greedy_select(X.iloc[f_tr], avo[f_tr], AVOID, max(KS) // 2)
    for k in KS:
        items = a_order[:k // 2] + v_order[:k - k // 2]
        m = ThresholdModel(ma, mv).fit(X.iloc[f_tr][items], anx[f_tr], avo[f_tr])
        cv[k].append(acc(yy[f_te], m.predict(X.iloc[f_te][items])))
        if k == K:
            for q in items:
                picked[q] += 1
out["cv_accuracy"] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "folds": v}
                      for k, v in cv.items()}
out["item_selection_frequency_k12"] = {q: n / 5 for q, n in picked.items() if n}
print({k: round(v["mean"], 3) for k, v in out["cv_accuracy"].items()})
print("selection frequency:", out["item_selection_frequency_k12"])

# ---------------------------------------------------------------- fixed K=12 on hold-out
items12 = select_items(Xtr, anx[tr], avo[tr], K)
m12 = ThresholdModel(med_a, med_v).fit(Xtr[items12], anx[tr], avo[tr])
proba12 = m12.predict_proba(Xte[items12])
pred12 = proba12.argmax(1)
yte = y[te]
n_te = len(te)
a_hat, v_hat = m12.scores(Xte[items12])
out["holdout_k12"] = {
    "accuracy": acc(yte, pred12),
    "accuracy_ci95": 1.96 * float(np.sqrt(acc(yte, pred12) * (1 - acc(yte, pred12)) / n_te)),
    "macro_f1": float(f1_score(yte, pred12, average="macro")),
}

# ---------------------------------------------------------------- 2. random-item baseline
print("[2] random baseline ...")
rand = []
for _ in range(300):
    items = list(rng.choice(ANXIETY, 6, replace=False)) + list(rng.choice(AVOID, 6, replace=False))
    m = ThresholdModel(med_a, med_v).fit(Xtr[items], anx[tr], avo[tr])
    rand.append(acc(yte, m.predict(Xte[items])))
out["random_items_k12"] = {"mean": float(np.mean(rand)), "p5": float(np.percentile(rand, 5)),
                           "p95": float(np.percentile(rand, 95)), "n_draws": len(rand)}
print(out["random_items_k12"])

# ---------------------------------------------------------------- 3. continuous scores
out["continuous_k12"] = {
    "anxiety": {"r2": float(r2_score(anx[te], a_hat)),
                "mae": float(np.abs(anx[te] - a_hat).mean()),
                "r": float(np.corrcoef(anx[te], a_hat)[0, 1])},
    "avoidance": {"r2": float(r2_score(avo[te], v_hat)),
                  "mae": float(np.abs(avo[te] - v_hat).mean()),
                  "r": float(np.corrcoef(avo[te], v_hat)[0, 1])},
}
print(out["continuous_k12"])

# ---------------------------------------------------------------- 4. error vs distance to cut-off
dist = np.minimum(np.abs(anx[te] - med_a), np.abs(avo[te] - med_v))
edges = [0, 0.1, 0.25, 0.5, 1.0, 5.0]
bins = []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (dist >= lo) & (dist < hi)
    bins.append({"range": [lo, hi], "n": int(m.sum()), "accuracy": acc(yte[m], pred12[m])})
out["error_by_distance_k12"] = bins
wrong = pred12 != yte
out["errors_within_0.25_of_cutoff_k12"] = float((dist[wrong] < 0.25).mean())
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.bar([f"{b['range'][0]}-{b['range'][1]}" if b['range'][1] < 5 else f">{b['range'][0]}" for b in bins],
       [b["accuracy"] for b in bins], color="#4c78a8")
for i, b in enumerate(bins):
    ax.text(i, b["accuracy"] + .01, f"n={b['n']}", ha="center", fontsize=8)
ax.set_ylim(0.4, 1.05); ax.set_xlabel("Distance of true score to nearest cut-off (scale points)")
ax.set_ylabel("Accuracy (12-item test)"); ax.set_title("Errors concentrate next to the cut-offs")
plt.tight_layout(); plt.savefig("reports/error_by_distance.png", dpi=150); plt.close()

# ---------------------------------------------------------------- 6. subgroups
sub = {}
dte = df.iloc[te].reset_index(drop=True)
for name, col in [("gender", dte.gender.map({1: "male", 2: "female", 3: "other"})),
                  ("age", __import__("pandas").cut(dte.age, [12, 19, 29, 39, 80],
                                                   labels=["13-19", "20-29", "30-39", "40+"])),
                  ("country", dte.country.where(dte.country.isin(dte.country.value_counts().index[:5]), "other"))]:
    sub[name] = {str(g): {"n": int((col == g).sum()), "accuracy": acc(yte[(col == g).values], pred12[(col == g).values])}
                 for g in sorted(col.dropna().unique(), key=str) if (col == g).sum() >= 50}
out["subgroups_k12"] = sub
print(sub)

# ---------------------------------------------------------------- 7. adaptive test
print("[7] adaptive test (takes a few minutes) ...")
params = cat.fit_params(X.iloc[tr].values, med_a, med_v)
raw_te = df[ITEMS].values[te]
cat_res, cat_probas = [], {}
for conf in CONFIDENCES:
    pred, used, proba = cat.simulate(params, raw_te, conf)
    cat_probas[conf] = proba
    r = {"confidence": conf, "accuracy": acc(yte, pred),
         "macro_f1": float(f1_score(yte, pred, average="macro")),
         "mean_items": float(used.mean()), "median_items": float(np.median(used)),
         "p10_items": float(np.percentile(used, 10)), "p90_items": float(np.percentile(used, 90)),
         "share_le_8_items": float((used <= 8).mean()), "share_ge_30_items": float((used >= 30).mean())}
    cat_res.append(r)
    print({k: round(v, 3) for k, v in r.items()})
out["cat"] = cat_res

# fixed-length accuracy interpolated at the CAT's average length
ks_arr = np.array(KS); acc_arr = np.array([out["cv_accuracy"][k]["mean"] for k in KS])
for r in cat_res:
    r["fixed_accuracy_at_same_mean_length"] = float(np.interp(r["mean_items"], ks_arr, acc_arr))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.errorbar(KS, acc_arr, yerr=[out["cv_accuracy"][k]["sd"] for k in KS], marker="o",
            label="Fixed-length test (5-fold CV)", c="gray")
ax.plot([r["mean_items"] for r in cat_res], [r["accuracy"] for r in cat_res], marker="s",
        c="crimson", label="Adaptive test (hold-out)")
for r in cat_res:
    ax.annotate(f"{r['confidence']:.0%}", (r["mean_items"], r["accuracy"]), textcoords="offset points",
                xytext=(6, -12), fontsize=8, color="crimson")
ax.set_xlabel("Average number of questions asked"); ax.set_ylabel("Accuracy vs. full 36-item verdict")
ax.set_title("Adaptive vs fixed-length test"); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.savefig("reports/cat_vs_fixed.png", dpi=150); plt.close()

# ---------------------------------------------------------------- 5. calibration
print("[5] calibration ...")
c90 = cat_probas[0.9]
out["calibration"] = {
    "fixed_k12": {"brier": brier(yte, proba12), "ece": ece(yte, proba12)},
    "adaptive_90": {"brier": brier(yte, c90), "ece": ece(yte, c90)},
}
print(out["calibration"])
fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, (title, p) in zip(axs, [("Fixed 12 items", proba12), ("Adaptive (90%)", c90)]):
    xs, ys, ns = reliability(yte, p)
    ax.plot([0.25, 1], [0.25, 1], "--", c="gray"); ax.plot(xs, ys, marker="o", c="#4c78a8")
    ax.set_title(title); ax.set_xlabel("Predicted probability of top class"); ax.grid(alpha=.3)
axs[0].set_ylabel("Observed accuracy")
plt.tight_layout(); plt.savefig("reports/calibration.png", dpi=150); plt.close()

Path("reports/analysis.json").write_text(json.dumps(out, indent=1, default=float))
print("Saved reports/analysis.json and figures")
