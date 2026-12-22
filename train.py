"""Train ECR-Lite: predict attachment style from a short list of ECR items.

Run:  python train.py --k 12

Outputs: models/ecr_lite.json (fixed-length model + adaptive-test parameters),
         models/norms.json (percentiles by age band),
         reports/results.json, reports/f1_vs_items.png, reports/confusion_matrix.png
For the extra evaluation (CV, calibration, adaptive test, ...) run `python analysis.py`.
"""
import argparse, json, urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import train_test_split

import cat
import norms
from model import (ANXIETY, AVOID, CLASSES, ITEMS, ThresholdModel, recode,
                   subscale_scores, to_label)

URL = ("https://raw.githubusercontent.com/haghish/openpsychometrics/"
       "master/ECR-data-1March2018/data.csv")
DATA = Path("data/ecr.csv")
MODEL_PATH = Path("models/ecr_lite.json")
SEED = 42


def load():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        print("Downloading dataset ...")
        urllib.request.urlretrieve(URL, DATA)
    df = pd.read_csv(DATA)
    n0 = len(df)
    df = df[(df[ITEMS] > 0).all(axis=1)]                     # 0 = unanswered
    df = df[df.age.between(13, 80) & df.gender.isin([1, 2, 3])]
    print(f"Respondents: {n0} -> {len(df)} after removing missing/invalid rows")
    return df.reset_index(drop=True)


def greedy_select(X, y, candidates, k):
    """Forward selection: add the item that most reduces the squared error
    of a linear fit to the (full-scale) subscale score."""
    chosen = []
    for _ in range(k):
        best = None
        for c in candidates:
            if c in chosen:
                continue
            A = np.c_[np.ones(len(X)), X[chosen + [c]].values]
            beta = np.linalg.lstsq(A, y, rcond=None)[0]
            sse = ((y - A @ beta) ** 2).sum()
            if best is None or sse < best[0]:
                best = (sse, c)
        chosen.append(best[1])
    return chosen


def select_items(X, anx, avo, k):
    if k >= 36:
        return list(ITEMS)
    ka = k // 2
    return greedy_select(X, anx, ANXIETY, ka) + greedy_select(X, avo, AVOID, k - ka)


def evaluate(Xtr, Xte, anx_tr, avo_tr, ytr, yte, k, med_a, med_v):
    items = select_items(Xtr, anx_tr, avo_tr, k)
    A, B = Xtr[items], Xte[items]
    models = {
        "Ridge + thresholds": ThresholdModel(med_a, med_v).fit(A, anx_tr, avo_tr),
        "Logistic regression": LogisticRegression(max_iter=2000).fit(A, ytr),
        "Gradient boosting": HistGradientBoostingClassifier(random_state=SEED).fit(A, ytr),
    }
    out = {}
    for name, m in models.items():
        p = m.predict(B)
        out[name] = {"accuracy": accuracy_score(yte, p),
                     "macro_f1": f1_score(yte, p, average="macro")}
    return items, models, out


def demographics_baseline(df, tr, te, y):
    D = pd.get_dummies(df[["age", "gender", "country"]].assign(
        country=df.country.where(df.country.isin(df.country.value_counts().index[:15]), "other")),
        columns=["country"])
    m = HistGradientBoostingClassifier(random_state=SEED).fit(D.loc[tr], y[tr])
    p = m.predict(D.loc[te])
    return {"accuracy": accuracy_score(y[te], p), "macro_f1": f1_score(y[te], p, average="macro")}


def split(df):
    """Train/test split + cut-offs. Cut-offs (medians) come from the TRAIN part only,
    so the test labels do not leak any information from the test respondents."""
    X = recode(df[ITEMS])
    anx, avo = subscale_scores(X)
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED)
    med_a, med_v = float(np.median(anx[tr])), float(np.median(avo[tr]))
    y = to_label(anx, avo, med_a, med_v)
    return X, anx, avo, y, tr, te, med_a, med_v


def main(k):
    df = load()
    X, anx, avo, y, tr, te, med_a, med_v = split(df)
    print("Cut-offs (train median):", dict(anxiety=med_a, avoidance=med_v))
    print("Class balance:", {c: round(float(f), 3) for c, f in zip(CLASSES, np.bincount(y) / len(y))})

    results = {"demographics_only": demographics_baseline(df, tr, te, y), "by_k": {}}
    print("Demographics only (age, gender, country):", results["demographics_only"])

    final = None
    for kk in sorted({4, 6, 8, 10, 12, 18, 36, k}):
        items, models, res = evaluate(X.iloc[tr], X.iloc[te], anx[tr], avo[tr],
                                      y[tr], y[te], kk, med_a, med_v)
        results["by_k"][kk] = res
        print(f"K={kk:>2}", {n: round(r["macro_f1"], 3) for n, r in res.items()})
        if kk == k:
            final = (items, models["Ridge + thresholds"])

    # ----- hold-out report for the chosen K -----
    items, m = final
    pred = m.predict(X.iloc[te][items])
    print(f"\nChosen K={k}, items: {items}")
    print(classification_report(y[te], pred, target_names=CLASSES, digits=3))
    results["chosen_k"], results["chosen_items"] = k, items

    # ----- plots -----
    ks = sorted(results["by_k"])
    plt.figure(figsize=(7, 4.5))
    for name in results["by_k"][ks[0]]:
        plt.plot(ks, [results["by_k"][x][name]["macro_f1"] for x in ks], marker="o", label=name)
    plt.axhline(results["demographics_only"]["macro_f1"], ls="--", c="gray", label="Demographics only")
    plt.xlabel("Number of questionnaire items used"); plt.ylabel("Macro F1 (hold-out)")
    plt.title("How many questions do we need?"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig("reports/f1_vs_items.png", dpi=150); plt.close()

    ConfusionMatrixDisplay.from_predictions(
        y[te], pred, display_labels=CLASSES, normalize="true", cmap="Blues", values_format=".2f")
    plt.title(f"Hold-out confusion matrix (K={k})"); plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png", dpi=150); plt.close()

    # ----- refit on all data for deployment (cut-offs = medians of all data) -----
    dmed_a, dmed_v = float(np.median(anx)), float(np.median(avo))
    items_all = select_items(X, anx, avo, k)
    deploy = ThresholdModel(dmed_a, dmed_v).fit(X[items_all], anx, avo)
    cat_params = cat.fit_params(X.values, dmed_a, dmed_v)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    MODEL_PATH.write_text(json.dumps({
        "k": k, "items": items_all, "model": deploy.to_dict(),
        "cat": {"mu": cat_params["mu"].tolist(), "cov": cat_params["cov"].tolist(),
                "med_a": dmed_a, "med_v": dmed_v},
        "n_respondents": int(len(df)),
    }))
    norms.save(norms.build(df.age, anx, avo))
    results["deployed_items"] = items_all
    Path("reports/results.json").write_text(json.dumps(results, indent=1))
    print(f"Saved {MODEL_PATH} and reports/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12, help="number of questionnaire items")
    main(ap.parse_args().k)
