"""End-to-end demonstration on synthetic data of the methods in swege.py.

Needs neither benchmark dataset, downloads nothing and runs on a laptop CPU in well under
a minute. The synthetic task has three classes, informative features that are noisy
copies of two latent signals, and rare binary "flag" columns unrelated to the label,
like the protocol indicators of CICIoMT2024. Trees almost never split on the flags, so
their attribution is near zero in every fit and their ranks stay near the bottom of the
list. RankCoV divides by the mean rank, so the same movement counts for little there,
and ESI ranks the flags as the most stable columns although their rank SD is larger
than that of the informative features.

Steps
  [1/6] five seeds of four models on the data with 30 injected null columns; ESI and
        rank dispersion from SHAP on validation rows
  [2/6] aggregate empirical screen (Tier-1), with the pooled count and BH for comparison
  [3/6] stability-importance correlation, over all features and within Tier-1
  [4/6] the five selection criteria at a fixed budget, scored on test rows with a
        random forest across the five seeds (the paper retrains four tree models), and
        Nogueira's Phi over leave-one-seed-out subsets
  [5/6] SWEGE with class-aligned signed agreement, tuned on validation rows, against
        the seven baselines and the alternative agreement definitions
  [6/6] SAFE on the per-seed scores, then implementation checks of the fast code paths
        against naive or library references

Every number in steps 1 to 6 comes from the fits made here; nothing is stubbed. The
implementation checks at the end run on small random arrays.
"""

import itertools
import warnings

import numpy as np
import scipy.stats as sp_stats
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

import swege as S

warnings.filterwarnings("ignore")

N_ROWS, N_INFORMATIVE, N_FLAGS, N_CLASSES = 6000, 6, 10, 3
N_EXPLAIN = 300                     # validation and test rows explained (SHAP_ROWS in the paper)
BUDGET = 4
MODELS = ("RandomForest", "ExtraTrees", "ShallowForest", "LogisticRegression")


def make_data(seed=S.SPLIT_SEED):
    rng = np.random.RandomState(seed)
    latent = rng.randn(N_ROWS, 2)
    y = np.digitize(latent[:, 0] + 0.6 * latent[:, 1] + 0.3 * rng.randn(N_ROWS),
                    [-0.6, 0.6])
    informative = np.column_stack([latent[:, i % 2] + 0.5 * rng.randn(N_ROWS)
                                   for i in range(N_INFORMATIVE)])
    flags = (rng.rand(N_ROWS, N_FLAGS) < 0.003).astype(float)
    names = [f"signal_{i}" for i in range(N_INFORMATIVE)] + [f"flag_{i}" for i in range(N_FLAGS)]
    return np.column_stack([informative, flags]), y, names


def split(X, y):
    """Stratified 70/15/15 split with one fixed seed."""
    Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=0.30, stratify=y,
                                              random_state=S.SPLIT_SEED)
    Xva, Xte, yva, yte = train_test_split(Xrest, yrest, test_size=0.50, stratify=yrest,
                                          random_state=S.SPLIT_SEED)
    return Xtr, Xva, Xte, ytr, yva, yte


def build(name, seed):
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=60, min_samples_leaf=3, random_state=seed,
                                      n_jobs=-1)
    if name == "ExtraTrees":
        return ExtraTreesClassifier(n_estimators=60, max_depth=12, min_samples_leaf=3,
                                    random_state=seed, n_jobs=-1)
    if name == "ShallowForest":
        return RandomForestClassifier(n_estimators=60, max_depth=5, max_features=0.5,
                                      random_state=seed, n_jobs=-1)
    return LogisticRegression(max_iter=2000)            # deterministic: same fit every seed


def signed_shap(name, model, X_bg, X_ex):
    """(n_samples, n_features, n_classes) signed SHAP: TreeSHAP for the forests,
    LinearSHAP for logistic regression."""
    import shap
    if name == "LogisticRegression":
        bg = X_bg[:S.LINEARSHAP_BACKGROUND]
        sv = shap.LinearExplainer(model, shap.maskers.Independent(bg, max_samples=len(bg))).shap_values(X_ex)
    else:
        sv = shap.TreeExplainer(model).shap_values(X_ex, check_additivity=False)
    a = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    return a if a.ndim == 3 else np.stack([-a, a], axis=-1)


def macro_f1(y, p):
    return f1_score(y, p, average="macro", zero_division=0)


def main():
    X, y, names = make_data()
    Xtr, Xva, Xte, ytr, yva, yte = split(X, y)
    n_real = len(names)

    print(f"[1/6] Stability on validation explanations: {len(MODELS)} models x "
          f"{len(S.SEEDS)} seeds, {S.N_NULL_COLUMNS} null columns added")
    (Xtr_a, Xva_a), real = S.inject_null_columns([Xtr, Xva])
    E, I, SD, MAD, RANKS, IMPS = [], [], [], [], [], []
    for name in MODELS:
        shaps = []
        for s in S.SEEDS:
            m = build(name, s).fit(Xtr_a, ytr)
            shaps.append(signed_shap(name, m, Xtr_a, Xva_a[:N_EXPLAIN]))
        ranks, imps = S.shap_ranks(shaps)
        e, rho = S.esi(ranks)
        disp = S.rank_dispersion(ranks)
        E.append(e); I.append(imps.mean(0)); SD.append(disp["sd"]); MAD.append(disp["mad"])
        RANKS.append(ranks); IMPS.append(imps)
        print(f"  {name:<19} mean pairwise rho {rho:.3f}, mean ESI over real columns "
              f"{e[real].mean():.3f}, top-3 Jaccard {S.topk_jaccard(ranks[:, real], 3):.2f}, "
              f"mean rank range {disp['range'][real].mean():.2f}")
    E, I, SD, MAD = (np.column_stack(v) for v in (E, I, SD, MAD))
    order = np.argsort(-E[real].mean(1), kind="mergesort")
    print(f"  {'feature':<11}{'ESI':>7}{'rank SD':>9}{'mean|SHAP|':>12}")
    for i in order[:6]:
        print(f"  {names[i]:<11}{E[i].mean():>7.3f}{SD[i].mean():>9.3f}{I[i].mean():>12.2e}")

    print("\n[2/6] Aggregate empirical screen (Equation 9)")
    A = S.aggregate_score(E, I, real)
    scr = S.empirical_screen(A, real)
    tier1 = [names[i] for i in np.nonzero(scr["tier1"])[0]]
    print(f"  p floor 1/(K+1) = {scr['p_floor']:.4f}; largest null aggregate {scr['null_max']:.4f}")
    print(f"  Tier-1 ({len(tier1)} of {n_real}): {tier1}")
    t1_scores = np.sort(A[real][scr["tier1"]])[::-1]
    print(f"  fallback engaged: {scr['fallback']}; advisory elbow over Tier-1: "
          f"{S.kneedle_cut(t1_scores)} features")
    pooled = S.pooled_null_count(S.s_combined(E, I, real), real)
    print(f"  comparison only: BH on the screen p keeps {int(scr['bh_reject'].sum())}, "
          f"pooled count with BH keeps {int(pooled['bh_reject'].sum())}")

    print("\n[3/6] Stability against importance across features (descriptive)")
    imp_real, t1 = I[real].mean(1), scr["tier1"]
    for label, stab in (("ESI", E[real].mean(1)), ("rank SD", -SD[real].mean(1)),
                        ("rank MAD", -MAD[real].mean(1))):
        r_all, _ = S.stability_importance_correlation(stab, imp_real)
        r_t1, _ = S.stability_importance_correlation(stab[t1], imp_real[t1])
        print(f"  {label:<9} all {n_real} features rho {r_all:+.2f}; "
              f"within Tier-1 rho {r_t1:+.2f}")

    print(f"\n[4/6] Selection at a fixed budget k = {BUDGET}: only the criterion varies")
    sc = S.criterion_scores(E[real], I[real], SD[real], MAD[real])
    per_seed = {}
    for crit in S.CRITERIA:
        cols = S.budget_selection(sc[crit], BUDGET)
        f1s = [macro_f1(yte, RandomForestClassifier(n_estimators=60, random_state=s, n_jobs=-1)
                        .fit(Xtr[:, cols], ytr).predict(Xte[:, cols])) for s in S.SEEDS]
        per_seed[crit] = f1s
        phi = S.nogueira_phi(S.leave_one_seed_out_subsets(RANKS, IMPS, crit, BUDGET, real))
        print(f"  {crit:<16} Macro-F1 {np.mean(f1s):.3f}  Phi {phi:.2f}  "
              f"{[names[i] for i in cols]}")

    print("\n[5/6] SWEGE on one committee (seed 42), tuned on validation rows")
    P_va, P_te, SV_va, SV_te = [], [], [], []
    for name in MODELS:
        m = build(name, S.SEEDS[0]).fit(Xtr, ytr)
        P_va.append(m.predict_proba(Xva[:N_EXPLAIN])); P_te.append(m.predict_proba(Xte[:N_EXPLAIN]))
        SV_va.append(signed_shap(name, m, Xtr, Xva[:N_EXPLAIN]))
        SV_te.append(signed_shap(name, m, Xtr, Xte[:N_EXPLAIN]))
    y_v, y_t = yva[:N_EXPLAIN], yte[:N_EXPLAIN]
    definitions = {
        "class-aligned signed": lambda sv, p: S.class_aligned_agreement(sv, p, signed=True),
        "class-aligned absolute": lambda sv, p: S.class_aligned_agreement(sv, p, signed=False),
        "predicted class": S.predicted_class_agreement,
        "class mean": lambda sv, p: S.class_mean_agreement(sv),
    }
    for label, fn in definitions.items():
        a_va, a_te = fn(SV_va, P_va), fn(SV_te, P_te)
        tau, ct, f_val = S.tune_swege(a_va, P_va, y_v)
        pred, w = S.swege_predict(a_te, P_te, tau, ct)
        print(f"  SWEGE, {label:<23} tau {tau:<4} ct {ct}  validation {f_val:.4f}  "
              f"test {macro_f1(y_t, pred):.4f}  agreement AUROC {S.agreement_auroc(a_te, P_te, y_t):.2f}")
    for label, pred in S.ensemble_baselines(P_va, y_v, P_te, N_CLASSES).items():
        print(f"  baseline {label:<22} test {macro_f1(y_t, pred):.4f}")

    print("\n[6/6] SAFE and implementation checks")
    dvt = 0.60          # the paper's DVT of 0.85 is set for the benchmarks, not this toy task
    for crit in ("esi_only", "combined"):
        v = S.safe_validate(per_seed[crit], dvt=dvt)
        print(f"  SAFE (DVT {dvt}), {crit:<9} selection: worst seed {v['worst']:.3f}, CoV "
              f"{v['cov_pct']:.2f}%, {'VALIDATED' if v['validated'] else 'NOT VALIDATED'}")

    def verdict(ok):
        return "MATCH" if ok else "*** DIFFERS ***"

    rng = np.random.RandomState(0)
    vecs = [rng.randn(50, 9) for _ in range(4)]
    naive = np.zeros((50, 4))
    for i, j in itertools.combinations(range(4), 2):
        for t in range(50):
            r_ = sp_stats.spearmanr(vecs[i][t], vecs[j][t])[0]
            naive[t, i] += r_; naive[t, j] += r_
    d = np.abs(S.rank_agreement(vecs) - naive / 3).max()
    print(f"  batched rank agreement vs scipy.spearmanr loop: max diff {d:.1e} (tol 1e-10)  {verdict(d < 1e-10)}")

    sv = [rng.randn(40, 7, 3) for _ in range(4)]
    pr = [rng.dirichlet(np.ones(3), 40) for _ in range(4)]
    pbar = np.mean(pr, axis=0)
    loop = np.zeros((40, 4))
    for t, c, k in itertools.product(range(40), range(3), range(4)):
        others = [sp_stats.spearmanr(sv[k][t, :, c], sv[l][t, :, c])[0] for l in range(4) if l != k]
        loop[t, k] += pbar[t, c] * np.mean(others)
    d = np.abs(S.class_aligned_agreement(sv, pr) - loop).max()
    print(f"  class-aligned agreement vs per-sample loop (Eq. 11): max diff {d:.1e} (tol 1e-10)  "
          f"{verdict(d < 1e-10)}")

    A_rand = rng.rand(25)
    mask = np.r_[np.ones(10, bool), np.zeros(15, bool)]
    p_loop = [(1 + sum(A_rand[k] >= A_rand[f] for k in range(10, 25))) / 16 for f in range(10)]
    d = np.abs(S.empirical_screen(A_rand, mask)["p"] - p_loop).max()
    print(f"  screen p vs explicit count over null columns: max diff {d:.1e} (exact)  {verdict(d == 0)}")

    from statsmodels.stats.multitest import multipletests
    pv = np.r_[np.full(6, 1 / 31), rng.rand(20)]
    same = np.array_equal(S.benjamini_hochberg(pv), multipletests(pv, 0.05, "fdr_bh")[0])
    print(f"  Benjamini-Hochberg vs statsmodels multipletests: {verdict(same)}")

    rk = rng.rand(5, 12).argsort(1) + 1.0
    d = np.abs(S.rank_cov(rk, normalise=False) - sp_stats.variation(rk, axis=0, ddof=1)).max()
    print(f"  RankCoV vs scipy.stats.variation (ddof=1): max diff {d:.1e} (tol 1e-12)  {verdict(d < 1e-12)}")

    Z = rng.rand(5, 20) < 0.3
    kb = Z.sum(1).mean()
    alt = 1 - np.var(Z.astype(float), axis=0, ddof=1).mean() / ((kb / 20) * (1 - kb / 20))
    d = abs(S.nogueira_phi(Z) - alt)
    print(f"  Nogueira Phi vs per-feature sample variances: abs diff {d:.1e} (tol 1e-12)  {verdict(d < 1e-12)}")


if __name__ == "__main__":
    main()
