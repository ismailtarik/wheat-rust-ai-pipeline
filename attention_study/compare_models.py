"""Comparaisons appariées sur le MÊME jeu de test (prédictions de test_predictions.csv).

Par graine et par candidat vs référence :
  * McNemar exact (binomial sur les paires discordantes), correction de Holm sur la famille
    des candidats de cette graine ;
  * IC95 % par bootstrap PAR GROUPES (group_id) de Δaccuracy et Δmacro-F1 : les quasi-doublons d'un
    groupe ne sont pas indépendants, un bootstrap par image sous-estimerait la variance.
Variabilité entre graines : moyenne ± écart-type (ddof=1) et Δ par graine, DESCRIPTIFS (n petit,
aucun test paramétrique entre graines). Rien ici ne conclut seul à une « significativité » globale.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def macro_f1(y, p, k, w=None):
    cm = np.bincount(y * k + p, weights=w, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return float(np.mean(np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)))


def acc(y, p, w=None):
    ok = (y == p).astype(float)
    return float(ok.mean() if w is None else (ok * w).sum() / w.sum())


def mcnemar_exact(y, p_ref, p_cand):
    b = int(((p_ref == y) & (p_cand != y)).sum())      # ref juste, candidat faux
    c = int(((p_ref != y) & (p_cand == y)).sum())      # ref faux, candidat juste
    n = b + c
    return b, c, (1.0 if n == 0 else float(binomtest(min(b, c), n, 0.5).pvalue))


def holm(pvals):
    order = np.argsort(pvals)
    m, adj, run = len(pvals), np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def cluster_boot(y, pr, pc, groups, k, B, rng):
    _, gi = np.unique(groups, return_inverse=True)
    ng = gi.max() + 1
    d_acc, d_f1 = [], []
    for _ in range(B):
        w = np.bincount(rng.integers(0, ng, ng), minlength=ng)[gi].astype(float)
        d_acc.append(acc(y, pc, w) - acc(y, pr, w))
        d_f1.append(macro_f1(y, pc, k, w) - macro_f1(y, pr, k, w))
    q = lambda v: tuple(np.percentile(v, [2.5, 97.5]))
    return q(d_acc), q(d_f1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="racine contenant <tag>/seed<k>/")
    ap.add_argument("--manifest", required=True, help="manifeste avec group_id (même split que l'entraînement)")
    ap.add_argument("--path-col", default="v3_destination_path")
    ap.add_argument("--group-col", default="group_id")
    ap.add_argument("--reference", default="E0")
    ap.add_argument("--candidates", nargs="*", default=None, help="défaut : tous les autres tags")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    runs = Path(a.runs)
    tags = sorted(p.name for p in runs.iterdir() if p.is_dir() and any(p.glob("seed*")))
    cands = a.candidates or [t for t in tags if t != a.reference]
    man = pd.read_csv(a.manifest)
    if a.group_col in man.columns:
        gmap = dict(zip(man[a.path_col], man[a.group_col]))
    else:
        print(f"ATTENTION : pas de colonne {a.group_col} -> bootstrap par image (IC trop optimistes)")
        gmap = {p: i for i, p in enumerate(man[a.path_col])}

    def load(tag, seed):
        f = runs / tag / f"seed{seed}" / "test_predictions.csv"
        return pd.read_csv(f) if f.exists() else None

    k = len(json.loads((runs / a.reference / f"seed{a.seeds[0]}" / "metrics.json").read_text())["classes"])
    rng = np.random.default_rng(a.rng)
    per_seed, pair_rows = [], []
    for s in a.seeds:
        ref = load(a.reference, s)
        if ref is None:
            print(f"réf. absente pour la graine {s}")
            continue
        y, pr = ref["y_true"].to_numpy(), ref["y_pred"].to_numpy()
        groups = ref[a.path_col].map(gmap).to_numpy()
        assert not pd.isna(groups).any(), "chemins de test absents du manifeste"
        per_seed.append(dict(tag=a.reference, seed=s, accuracy=acc(y, pr), macro_f1=macro_f1(y, pr, k)))
        rows = []
        for t in cands:
            c = load(t, s)
            if c is None:
                continue
            assert (c[a.path_col].values == ref[a.path_col].values).all(), f"{t}: test non aligné avec la référence"
            pc = c["y_pred"].to_numpy()
            per_seed.append(dict(tag=t, seed=s, accuracy=acc(y, pc), macro_f1=macro_f1(y, pc, k)))
            b, cc, p = mcnemar_exact(y, pr, pc)
            (alo, ahi), (flo, fhi) = cluster_boot(y, pr, pc, groups, k, a.boot, rng)
            rows.append(dict(reference=a.reference, candidate=t, seed=s, n_test=len(y),
                             d_acc=acc(y, pc) - acc(y, pr), d_acc_ci_lo=alo, d_acc_ci_hi=ahi,
                             d_f1=macro_f1(y, pc, k) - macro_f1(y, pr, k), d_f1_ci_lo=flo, d_f1_ci_hi=fhi,
                             ref_right_cand_wrong=b, ref_wrong_cand_right=cc, mcnemar_p=p))
        if rows:
            adj = holm([r["mcnemar_p"] for r in rows])
            for r, ap_ in zip(rows, adj):
                r["mcnemar_p_holm"] = float(ap_)
            pair_rows += rows

    ps = pd.DataFrame(per_seed)
    summ = ps.groupby("tag")[["accuracy", "macro_f1"]].agg(["mean", "std", "count"]).round(4)
    pr_df = pd.DataFrame(pair_rows)
    if len(pr_df):
        agg = pr_df.groupby("candidate").agg(
            mean_d_acc=("d_acc", "mean"), mean_d_f1=("d_f1", "mean"),
            seeds_d_f1_positive=("d_f1", lambda v: int((v > 0).sum())), n_seeds=("d_f1", "size"),
            seeds_holm_p_lt_005=("mcnemar_p_holm", lambda v: int((v < 0.05).sum()))).round(4)
        print("\n=== Moyenne ± écart-type entre graines ===\n", summ.to_string())
        print("\n=== Δ vs", a.reference, "(moyenne sur graines, descriptif) ===\n", agg.to_string())
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        ps.to_csv(out / "per_seed_metrics.csv", index=False)
        summ.to_csv(out / "summary_mean_std.csv")
        pr_df.to_csv(out / "paired_comparisons.csv", index=False)
        print("écrit dans", out)


if __name__ == "__main__":
    main()
