"""
run_art.py - Fuzzy ARTMAP novelty detection + adaptive learning, combined with the MLP.

Usage:
    .venv\\Scripts\\python run_art.py

Needs: processed/data.npz, models/mlp.pt (from preprocess.py and train_mlp.py)
Writes: models/art_known.npz, models/art_adapted.npz, results/art_results.json

Pipeline per record:
    ART: does any learned category match it (match >= tau)?
       no  -> "Unfamiliar"
       yes -> if the winning category is a NEW class (PortScan) use that label,
              otherwise the MLP classifies it (the MLP is never retrained).
Tuning uses only KNOWN-class validation data. PortScan is touched only for reporting.
"""
import copy
import json
import os
import time

import numpy as np
from sklearn.metrics import classification_report, roc_auc_score

from fuzzy_artmap import FuzzyARTMAP

# ----------------------------- settings ---------------------------------
SEED = 42
RHO_GRID = [0.60, 0.70, 0.80, 0.90]   # training vigilance values to try
TARGET_FLAG = 0.05                    # accept flagging 5% of KNOWN validation traffic
VAL_N, TEST_N, FRI_N = 20000, 40000, 10000
CURVE_N = [0, 5, 10, 25, 50, 100, 250, 500]   # labelled PortScan samples for the curve
CURVE_KNOWN, CURVE_FRI = 5000, 5000
NEW_CLASS_ID = 3                      # PortScan
SHOW = ["Benign", "BruteForce", "DoS", "PortScan", "Unfamiliar"]

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

_mlp = {}


def mlp_predict(X):
    """Class index from the trained MLP (torch is imported lazily)."""
    import torch
    import torch.nn as nn
    if "model" not in _mlp:
        ck = torch.load("models/mlp.pt", map_location="cpu")
        layers, prev = [], ck["n_in"]
        for h in ck["hidden"]:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(ck["dropout"])]
            prev = h
        layers.append(nn.Linear(prev, ck["n_out"]))
        net = nn.Sequential(*layers)
        net.load_state_dict({k.replace("net.", "", 1): v for k, v in ck["state_dict"].items()})
        net.eval()
        _mlp["model"] = net
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 20000):
            out.append(_mlp["model"](torch.from_numpy(X[i:i + 20000])).argmax(1).numpy())
    return np.concatenate(out)


def hybrid_predict(art, X, tau, mlp_pred):
    """-1 = unfamiliar, else class id."""
    _, win, has = art.analyse(X, tau)
    lab = art.label_of(win, has)
    return np.where(lab == -1, -1, np.where(lab >= NEW_CLASS_ID, lab, mlp_pred))


def macro_f1(y, p, labels):
    f = []
    for c in labels:
        tp = ((p == c) & (y == c)).sum()
        fp = ((p == c) & (y != c)).sum()
        fn = ((p != c) & (y == c)).sum()
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def conf_matrix(y, p, n_true):
    cm = np.zeros((n_true, 5), dtype=int)
    np.add.at(cm, (y, np.where(p == -1, 4, p)), 1)
    return cm


def main():
    t_start = time.time()
    rng = np.random.default_rng(SEED)
    d = np.load("processed/data.npz")
    meta = json.load(open("processed/meta.json"))
    classes = meta["known_classes"]
    n_known = len(classes)

    def sub(X, y, n):
        idx = rng.permutation(len(X))[:n]
        return X[idx], (None if y is None else y[idx])

    X_train, y_train = d["X_train"], d["y_train"].astype(int)
    X_val, y_val = sub(d["X_val"], d["y_val"].astype(int), VAL_N)
    X_test, y_test = sub(d["X_test"], d["y_test"].astype(int), TEST_N)
    X_ps = d["X_ps_test"]
    X_fri, _ = sub(d["X_fri_benign"], None, FRI_N)
    X_adapt = d["X_ps_adapt"][rng.permutation(len(d["X_ps_adapt"]))]
    n_feat = X_train.shape[1]
    print(f"Train {len(X_train):,} | val(sub) {len(X_val):,} | test(sub) {len(X_test):,} | "
          f"PortScan test {len(X_ps):,} | Friday benign(sub) {len(X_fri):,}")

    # ---------------- 1. tune vigilance on KNOWN validation data only -------
    print(f"\n=== 1. Tuning (known classes only, target flag rate {TARGET_FLAG:.0%}) ===")
    print(f"{'rho':>5} {'categories':>11} {'tau':>7} {'familiar acc':>13} {'macro-F1':>9}")
    best, rows = None, []
    for rho in RHO_GRID:
        t0 = time.time()
        print(f"  training rho={rho} ...")
        art = FuzzyARTMAP(n_feat, rho=rho).fit(X_train, y_train, seed=SEED)
        mm, _, _ = art.analyse(X_val, 0.0)
        tau = float(np.percentile(mm, TARGET_FLAG * 100))
        _, win, has = art.analyse(X_val, tau)
        lab = art.label_of(win, has)
        fam = lab != -1
        acc = float((lab[fam] == y_val[fam]).mean())
        f1 = macro_f1(y_val[fam], lab[fam], range(n_known))
        rows.append({"rho": rho, "categories": int(art.C), "tau": tau,
                     "familiar_accuracy": acc, "macro_f1": f1})
        print(f"{rho:>5} {art.C:>11,} {tau:>7.3f} {acc:>13.4f} {f1:>9.4f}   ({time.time() - t0:.0f}s)")
        if best is None or f1 > best[0]:
            best = (f1, rho, tau, art)
    _, rho, tau, art = best
    print(f"\nChosen: rho={rho}, tau={tau:.3f}, categories={art.C:,}")
    art.save("models/art_known.npz")

    # ---------------- 2. evaluate BEFORE adaptation -------------------------
    print("\n=== 2. Before adaptation ===")
    mp_test, mp_ps, mp_fri = mlp_predict(X_test), mlp_predict(X_ps), mlp_predict(X_fri)
    mm_test, _, _ = art.analyse(X_test, 0.0)
    mm_ps, _, _ = art.analyse(X_ps, 0.0)
    mm_fri, _, _ = art.analyse(X_fri, 0.0)
    p_test = np.where(mm_test < tau, -1, mp_test)
    p_ps = np.where(mm_ps < tau, -1, mp_ps)
    p_fri = np.where(mm_fri < tau, -1, mp_fri)

    flag_known, flag_ps, flag_fri = (p_test == -1).mean(), (p_ps == -1).mean(), (p_fri == -1).mean()
    acc_known = float((p_test[p_test != -1] == y_test[p_test != -1]).mean())
    ps_missed_as = {c: float((p_ps == i).mean()) for i, c in enumerate(classes)}
    auroc = float(roc_auc_score(np.r_[np.zeros(len(mm_test)), np.ones(len(mm_ps))],
                                1 - np.r_[mm_test, mm_ps]))
    print(f"  Known test flagged as unfamiliar (false alarms): {flag_known:.1%}")
    print(f"  Known test accuracy on accepted records:          {acc_known:.4f}")
    print(f"  Friday benign flagged (different-day check):      {flag_fri:.1%}")
    print(f"  PortScan flagged as unfamiliar (detection rate):  {flag_ps:.1%}")
    print(f"  PortScan missed, passed to MLP as: "
          + ", ".join(f"{c} {v:.1%}" for c, v in ps_missed_as.items()))
    print(f"  Novelty-score AUROC (known vs PortScan):          {auroc:.3f}")

    # sensitivity analysis (reporting only, NOT used for tuning)
    mm_val, _, _ = art.analyse(X_val, 0.0)
    sweep = []
    print("\n  Sensitivity (reporting only): known flag target vs PortScan detection")
    for q in [1, 2, 5, 10, 20]:
        t = float(np.percentile(mm_val, q))
        sweep.append({"target_flag_pct": q, "tau": t,
                      "known_flagged": float((mm_test < t).mean()),
                      "friday_benign_flagged": float((mm_fri < t).mean()),
                      "portscan_flagged": float((mm_ps < t).mean())})
        s = sweep[-1]
        print(f"    {q:>2}%  tau={t:.3f}  known {s['known_flagged']:.1%}  "
              f"friday benign {s['friday_benign_flagged']:.1%}  PortScan {s['portscan_flagged']:.1%}")

    X_all = np.vstack([X_test, X_ps])
    y_all = np.r_[y_test, np.full(len(X_ps), NEW_CLASS_ID)]
    mp_all = np.r_[mp_test, mp_ps]
    p_before = np.r_[p_test, p_ps]
    cm_before = conf_matrix(y_all, p_before, 4)

    # ---------------- 3. adaptive learning ----------------------------------
    print(f"\n=== 3. Adaptive learning ({len(X_adapt)} labelled PortScan records) ===")
    base = copy.deepcopy(art)
    hist = [{"seen": 0, "categories": int(art.C), "portscan_categories": 0}]
    adapted = copy.deepcopy(base)
    for s in range(0, len(X_adapt), 10):
        adapted.partial_fit(X_adapt[s:s + 10], np.full(len(X_adapt[s:s + 10]), NEW_CLASS_ID))
        hist.append({"seen": s + len(X_adapt[s:s + 10]), "categories": int(adapted.C),
                     "portscan_categories": int((adapted.labels[:adapted.C] == NEW_CLASS_ID).sum())})
    adapted.save("models/art_adapted.npz")
    print(f"  categories: {base.C:,} -> {adapted.C:,} "
          f"({hist[-1]['portscan_categories']} PortScan categories)")

    # learning curve on small subsets
    curve = []
    Xk_c, yk_c = X_test[:CURVE_KNOWN], y_test[:CURVE_KNOWN]
    mk_c, mf_c = mp_test[:CURVE_KNOWN], mp_fri[:CURVE_FRI]
    print(f"\n  {'n labelled':>10} {'PortScan recall':>16} {'known acc':>10} "
          f"{'benign->PortScan':>17} {'known still ok':>15}")
    for n in CURVE_N:
        a = copy.deepcopy(base)
        if n:
            a.partial_fit(X_adapt[:n], np.full(n, NEW_CLASS_ID))
        pp = hybrid_predict(a, X_ps, tau, mp_ps)
        pk = hybrid_predict(a, Xk_c, tau, mk_c)
        pf = hybrid_predict(a, X_fri[:CURVE_FRI], tau, mf_c)
        ok = pk != -1
        row = {"n_labelled": n,
               "portscan_recall": float((pp == NEW_CLASS_ID).mean()),
               "known_accuracy_accepted": float((pk[ok] == yk_c[ok]).mean()),
               "known_to_portscan": float((pk == NEW_CLASS_ID).mean()),
               "friday_benign_to_portscan": float((pf == NEW_CLASS_ID).mean())}
        curve.append(row)
        print(f"  {n:>10} {row['portscan_recall']:>16.1%} {row['known_accuracy_accepted']:>10.4f} "
              f"{row['friday_benign_to_portscan']:>17.1%} {row['known_to_portscan']:>15.1%}")

    # ---------------- 4. evaluate AFTER adaptation (all records) ------------
    print("\n=== 4. After adaptation (retest on separate PortScan + all old classes) ===")
    p_after = hybrid_predict(adapted, X_all, tau, mp_all)
    p_fri_after = hybrid_predict(adapted, X_fri, tau, mp_fri)
    cm_after = conf_matrix(y_all, p_after, 4)
    n_k = len(X_test)
    acc_after = float((p_after[:n_k][p_after[:n_k] != -1] == y_test[p_after[:n_k] != -1]).mean())
    print(f"  Known accuracy on accepted records: before {acc_known:.4f} -> after {acc_after:.4f}")
    print(f"  PortScan classified as PortScan:    before 0.0% -> after "
          f"{(p_after[n_k:] == NEW_CLASS_ID).mean():.1%}")
    print(f"  Friday benign mislabelled PortScan: {(p_fri_after == NEW_CLASS_ID).mean():.1%}")
    print("\n  Per-class report after adaptation (unfamiliar counts as a miss):")
    rep_after = classification_report(y_all, p_after, labels=[0, 1, 2, 3],
                                      target_names=classes + ["PortScan"], digits=3,
                                      zero_division=0, output_dict=True)
    rep_before = classification_report(y_all, p_before, labels=[0, 1, 2, 3],
                                       target_names=classes + ["PortScan"], digits=3,
                                       zero_division=0, output_dict=True)
    print(classification_report(y_all, p_after, labels=[0, 1, 2, 3],
                                target_names=classes + ["PortScan"], digits=3, zero_division=0))
    print("  Confusion matrix after (rows true Benign/BruteForce/DoS/PortScan; "
          "cols Benign/BruteForce/DoS/PortScan/Unfamiliar):")
    print(cm_after)

    results = {
        "classes": classes + ["PortScan"], "columns": SHOW,
        "tuning_grid": rows, "chosen": {"rho": rho, "tau": tau, "target_flag": TARGET_FLAG,
                                         "categories_before": int(base.C),
                                         "categories_after": int(adapted.C)},
        "before": {"known_flagged": float(flag_known), "known_accuracy_accepted": acc_known,
                   "friday_benign_flagged": float(flag_fri), "portscan_flagged": float(flag_ps),
                   "portscan_passed_to_mlp_as": ps_missed_as, "novelty_auroc": auroc,
                   "report": rep_before, "confusion_matrix": cm_before.tolist()},
        "after": {"known_accuracy_accepted": acc_after,
                  "portscan_recall": float((p_after[n_k:] == NEW_CLASS_ID).mean()),
                  "friday_benign_to_portscan": float((p_fri_after == NEW_CLASS_ID).mean()),
                  "report": rep_after, "confusion_matrix": cm_after.tolist()},
        "sensitivity": sweep, "category_history": hist, "learning_curve": curve,
        "eval_sizes": {"val": len(X_val), "test": len(X_test), "portscan": len(X_ps),
                       "friday_benign": len(X_fri), "adapt": len(X_adapt)},
    }
    json.dump(results, open("results/art_results.json", "w"), indent=2)
    print(f"\nSaved models/art_known.npz, models/art_adapted.npz, results/art_results.json "
          f"({time.time() - t_start:.0f}s total)")


if __name__ == "__main__":
    main()
