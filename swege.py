"""Reference implementation of the methods in "Stably Irrelevant: Why Explanation
Stability Alone Selects the Wrong Features in IoMT Intrusion Detection".

Every function corresponds to a numbered equation or a named procedure in the paper.
Settings that affect reported results are module constants or arguments: the number of
null columns, the selection budgets, the tie rule of the rank median absolute deviation,
the SWEGE grids and the SAFE thresholds. Numerical safeguards (probability clipping at
1e-12, the temperature bounds of the calibrated mixture, the optimiser iteration limit)
are fixed in the code, as in the paper's runs.

Map from the paper to this module

    mean |SHAP| (Eq. 1) ...................... mean_abs_shap
    ranks across seeds, average ties .......... shap_ranks
    rank coefficient of variation (Eq. 2, 3) .. rank_cov
    mean pairwise Spearman (Eq. 4) ............ mean_pairwise_rho
    top-k Jaccard (Eq. 5) ..................... topk_jaccard
    Explanation Stability Index (Eq. 6) ....... esi
    rank SD, MAD and range .................... rank_dispersion
    combined score (Eq. 7) .................... s_combined
    aggregate over models (Eq. 8) ............. aggregate_score
    null-column injection ..................... inject_null_columns
    aggregate empirical screen (Eq. 9) ........ empirical_screen
    pooled count over model-null pairs ........ pooled_null_count
    Benjamini-Hochberg comparison ............. benjamini_hochberg
    advisory elbow ............................ kneedle_cut
    selection criteria at a fixed budget ...... criterion_scores, budget_selection
    subset stability (Nogueira et al.) ........ nogueira_phi, leave_one_seed_out_subsets
    stability-importance correlation .......... stability_importance_correlation
    pairwise agreement (Eq. 10) ............... rank_agreement
    class-aligned agreement (Eq. 11) .......... class_aligned_agreement
    alternative agreement definitions ......... predicted_class_agreement, class_mean_agreement
    confidence gate, weights (Eq. 12, 13) ..... swege_weights
    ensemble prediction (Eq. 14) .............. swege_predict
    grid search on validation rows (Eq. 15) ... tune_swege
    agreement as an error signal .............. agreement_auroc
    seven baselines ........................... ensemble_baselines
    SAFE protocol ............................. safe_validate
"""

import itertools

import numpy as np
import scipy.stats as sp_stats
from scipy import optimize
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

__all__ = [
    "SEEDS", "SPLIT_SEED", "SPLIT_FRACTIONS", "N_NULL_COLUMNS", "NULL_SEED", "FDR_ALPHA",
    "KNEEDLE_S", "BUDGETS", "CRITERIA", "MAD_TIE_WEIGHT", "SHAP_ROWS",
    "DEEPSHAP_BACKGROUND", "LINEARSHAP_BACKGROUND", "TAU_GRID", "CT_GRID", "DVT",
    "COV_MARGIN",
    "mean_abs_shap", "shap_ranks", "rank_cov", "mean_pairwise_rho", "topk_jaccard", "esi",
    "rank_dispersion", "s_combined", "aggregate_score", "inject_null_columns",
    "empirical_screen", "pooled_null_count", "benjamini_hochberg", "kneedle_cut",
    "criterion_scores", "budget_selection", "nogueira_phi", "leave_one_seed_out_subsets",
    "stability_importance_correlation", "rank_agreement", "class_aligned_agreement",
    "predicted_class_agreement", "class_mean_agreement", "swege_weights", "swege_predict",
    "tune_swege", "agreement_auroc", "ensemble_baselines", "safe_validate",
]

# Settings used in the paper.
SEEDS = (42, 123, 270, 789, 1001)          # training seeds; the split is fixed
SPLIT_SEED = 42                            # one stratified split per dataset
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)       # train, validation, test
N_NULL_COLUMNS = 30                        # injected standard-normal columns, K
NULL_SEED = 0
FDR_ALPHA = 0.05
KNEEDLE_S = 1.0                            # advisory elbow only
BUDGETS = {"IoMT-IND2026": (3, 5, 7), "CICIoMT2024": (5, 9, 17)}
CRITERIA = ("esi_only", "sd_only", "mad_only", "importance_only", "combined")
MAD_TIE_WEIGHT = 1e-6                      # rank MAD ties are broken by rank SD
SHAP_ROWS = 10_000                         # first rows of validation and of test explained
DEEPSHAP_BACKGROUND = 50
LINEARSHAP_BACKGROUND = 1_000
TAU_GRID = (0.1, 0.25, 0.5, 0.75, 1.0, 2.0)
CT_GRID = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DVT = 0.85                                 # SAFE deployment viability threshold (Macro-F1)
COV_MARGIN = 0.10                          # SAFE coefficient-of-variation condition


# ---------------------------------------------------------------- stability measures

def mean_abs_shap(shap_values):
    """Equation 1. Mean absolute SHAP value per feature.

    Accepts (n_samples, n_features) or (n_samples, n_features, n_classes); for the
    three-dimensional case the mean runs over samples and classes.
    """
    a = np.abs(np.asarray(shap_values, dtype=float))
    return a.mean(axis=(0, 2)) if a.ndim == 3 else a.mean(axis=0)


def shap_ranks(shap_per_seed):
    """Rank every feature by mean |SHAP| in each training run, rank 1 = most important.

    Ties receive their average rank (scipy.stats.rankdata), so columns that receive
    exactly zero attribution share one rank in every run and their rank cannot move.

    shap_per_seed: sequence of SHAP arrays, one per training seed of one model.
    Returns (n_seeds, n_features) ranks and (n_seeds, n_features) importances.
    """
    imps = np.array([mean_abs_shap(sv) for sv in shap_per_seed])
    ranks = np.array([sp_stats.rankdata(-v) for v in imps])
    return ranks, imps


def rank_cov(ranks, normalise=True):
    """Equations 2 and 3. Coefficient of variation of each feature's rank across seeds
    (sample standard deviation, ddof=1, over the mean rank), divided by its maximum over
    the columns present so that the result lies in [0, 1].

    The maximum runs over every column in the run, injected null columns included, so
    adding or removing one volatile column rescales every other value. The mean rank in
    the denominator makes the same movement count for less near the bottom of the list.

    A model with a deterministic fit ranks every feature identically in every run; the
    maximum is then zero and the normalised value is set to zero, which gives ESI = 1.
    """
    r = np.asarray(ranks, dtype=float)
    mu = r.mean(axis=0)
    cov = np.where(mu > 0, r.std(axis=0, ddof=1) / np.where(mu > 0, mu, 1.0), 0.0)
    if not normalise:
        return cov
    mx = cov.max()
    return cov / mx if mx > 0 else np.zeros_like(cov)


def mean_pairwise_rho(ranks):
    """Equation 4. Mean Spearman correlation over all pairs of seeds' full rank vectors.
    One scalar per model: it scales every feature of that model equally."""
    r = np.asarray(ranks, dtype=float)
    return float(np.mean([sp_stats.spearmanr(r[i], r[j])[0]
                          for i, j in itertools.combinations(range(r.shape[0]), 2)]))


def topk_jaccard(ranks, k):
    """Equation 5. Mean Jaccard overlap of the top-k feature sets over all seed pairs.
    Reported next to ESI; not part of it. Ties in rank are broken by column order."""
    tops = [set(np.argsort(row, kind="mergesort")[:k]) for row in np.asarray(ranks)]
    return float(np.mean([len(a & b) / len(a | b)
                          for a, b in itertools.combinations(tops, 2)]))


def esi(ranks):
    """Equation 6. ESI(f) = (1 - normalised RankCoV(f)) x mean pairwise Spearman.

    ranks: (n_seeds, n_features) from shap_ranks for one model.
    Returns (esi_per_feature, mean_rho).

    The most volatile column of every non-deterministic model gets ESI 0 whatever the
    size of its movement, so ESI is a relative scale within one model and run.
    """
    rho = mean_pairwise_rho(ranks)
    return (1.0 - rank_cov(ranks)) * rho, rho


def rank_dispersion(ranks):
    """Rank standard deviation, median absolute deviation and range across seeds.
    None of the three divides by the mean rank, so they treat every position alike.
    Lower means more stable. Returns a dict of (n_features,) arrays."""
    r = np.asarray(ranks, dtype=float)
    return {"sd": r.std(axis=0, ddof=1),
            "mad": np.median(np.abs(r - np.median(r, axis=0)), axis=0),
            "range": r.max(axis=0) - r.min(axis=0)}


# ---------------------------------------------------------------- screen and selection

def s_combined(esi_values, importance, real_mask=None):
    """Equation 7. S(f) = ESI(f) x importance(f) / max importance over the real features.

    real_mask marks the real features; the maximum ignores injected null columns, so
    they never set the scale. Works per model on 1-D inputs or column-wise on
    (n_columns, n_models) arrays.
    """
    e = np.asarray(esi_values, dtype=float)
    imp = np.asarray(importance, dtype=float)
    real = np.ones(imp.shape[0], bool) if real_mask is None else np.asarray(real_mask, bool)
    mx = imp[real].max(axis=0)
    mx = np.where(mx > 0, mx, 1.0)
    return e * imp / mx


def aggregate_score(esi_by_model, importance_by_model, real_mask=None):
    """Equation 8. A(f) = mean over the Q models of S(f).

    Both inputs are (n_columns, n_models); real features and null columns are scored in
    exactly the same way, which is what makes the null aggregates exchangeable draws.
    """
    return s_combined(esi_by_model, importance_by_model, real_mask).mean(axis=1)


def inject_null_columns(splits, n_columns=N_NULL_COLUMNS, seed=NULL_SEED):
    """Append n_columns standard-normal columns to each split, drawing every split in turn
    from one RNG stream, so every model and every training seed sees the same null columns.

    splits: list of (n_rows, n_features) arrays, e.g. [X_train, X_val, X_test].
    The draws are stored in single precision, as in the paper's runs.
    Returns (list of augmented arrays, boolean mask of real columns).
    """
    rng = np.random.RandomState(seed)
    out = [np.column_stack([np.asarray(X, float),
                            rng.randn(len(X), n_columns).astype(np.float32)])
           for X in splits]
    n_feat = np.asarray(splits[0]).shape[1]
    return out, np.r_[np.ones(n_feat, bool), np.zeros(n_columns, bool)]


def benjamini_hochberg(p, alpha=FDR_ALPHA):
    """Benjamini-Hochberg step-up procedure. Returns a boolean rejection array."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p, kind="mergesort")
    passed = p[order] <= alpha * np.arange(1, n + 1) / n
    reject = np.zeros(n, bool)
    if passed.any():
        reject[order[: np.nonzero(passed)[0].max() + 1]] = True
    return reject


def empirical_screen(aggregate, real_mask, alpha=FDR_ALPHA):
    """Equation 9. Aggregate empirical screen against K injected null columns.

        p(f) = (1 + #{k : A(null_k) >= A(f)}) / (1 + K),   Tier-1 = {f : A(f) > max_k A(null_k)}

    A Tier-1 feature therefore sits at the floor 1/(K + 1). The screen is empirical: a
    column exchangeable with the Gaussian nulls passes with probability at most
    1/(K + 1), and no false-discovery rate across features is claimed, since every p
    shares the same null draws. If no feature or every feature passes, the top half by
    A is kept instead. Benjamini-Hochberg on p is returned for comparison only.
    """
    A = np.asarray(aggregate, dtype=float)
    real = np.asarray(real_mask, bool)
    a_real, a_null = A[real], A[~real]
    if not (np.isfinite(a_real).all() and np.isfinite(a_null).all()):
        raise ValueError("non-finite aggregate scores cannot be screened")
    K = len(a_null)
    p = (1.0 + (a_null[None, :] >= a_real[:, None]).sum(axis=1)) / (1.0 + K)
    tier1 = a_real > a_null.max()
    fallback = tier1.sum() in (0, len(tier1))
    if fallback:
        keep = np.argsort(-a_real, kind="mergesort")[: max(len(a_real) // 2, 2)]
        tier1 = np.zeros(len(a_real), bool)
        tier1[keep] = True
    return {"p": p, "tier1": tier1, "p_floor": 1.0 / (1.0 + K), "fallback": bool(fallback),
            "null_max": float(a_null.max()), "bh_reject": benjamini_hochberg(p, alpha)}


def pooled_null_count(scores_by_model, real_mask, alpha=FDR_ALPHA):
    """Comparison quantity: the count pooled over model-null pairs,

        p_pool(f) = (1 + #{(m, k) : S_m(null_k) >= S_m(f)}) / (1 + K Q).

    Its nominal floor 1/(KQ + 1) overstates the evidence, because the KQ comparisons
    share null columns and fitted models. Reported next to the screen, not used to select.
    """
    S = np.asarray(scores_by_model, dtype=float)
    real = np.asarray(real_mask, bool)
    s_real, s_null = S[real], S[~real]
    K, Q = s_null.shape
    counts = (s_null[None, :, :] >= s_real[:, None, :]).sum(axis=(1, 2))
    p = (1.0 + counts) / (1.0 + K * Q)
    return {"p": p, "bh_reject": benjamini_hochberg(p, alpha)}


def kneedle_cut(sorted_scores, sensitivity=KNEEDLE_S):
    """Advisory elbow (Kneedle) on the aggregate scores A of the Tier-1 features, sorted
    in descending order. Returns the number of features above the elbow, or None when no
    elbow is found. Reported only; it is not a selection rule."""
    from kneed import KneeLocator
    s = np.asarray(sorted_scores, dtype=float)
    if len(s) <= 2:
        return len(s)
    knee = KneeLocator(range(len(s)), s, curve="convex", direction="decreasing",
                       S=sensitivity).knee
    return None if knee is None else knee + 1


def criterion_scores(esi_by_model, importance_by_model, sd_by_model, mad_by_model):
    """Scores of the five selection criteria over the real features (higher = first).

    Inputs are (n_features, n_models) arrays restricted to the real features.
      esi_only        mean ESI over models
      sd_only         minus the mean rank SD
      mad_only        minus the mean rank MAD; ties broken by rank SD
      importance_only mean of each model's importance divided by its maximum
      combined        aggregate A of Equation 8
    Stability-only criteria ignore importance. Non-finite inputs (for instance the ESI of
    a model whose columns all tie in every seed) are refused rather than ranked.
    """
    E = np.asarray(esi_by_model, float)
    I = np.asarray(importance_by_model, float)
    SD = np.asarray(sd_by_model, float)
    MAD = np.asarray(mad_by_model, float)
    if not all(np.isfinite(a).all() for a in (E, I, SD, MAD)):
        raise ValueError("criterion scores need finite ESI, importance and dispersion")
    mx = I.max(axis=0)
    In = I / np.where(mx > 0, mx, 1.0)
    return {"esi_only": E.mean(1), "sd_only": -SD.mean(1),
            "mad_only": -MAD.mean(1) - MAD_TIE_WEIGHT * SD.mean(1),
            "importance_only": In.mean(1), "combined": (E * In).mean(1)}


def budget_selection(scores, k):
    """Indices of the k highest-scoring features (stable order for ties)."""
    if not np.isfinite(np.asarray(scores, float)).all():
        raise ValueError("budget_selection received non-finite scores")
    return list(np.argsort(-np.asarray(scores, float), kind="mergesort")[:k])


def nogueira_phi(Z):
    """Stability of selected subsets (Nogueira, Sechidis and Brown, 2018).

    Z: (n_runs, n_features) binary selection matrix. Corrects for subset size and for
    the agreement expected by chance; 1 means the same subset in every run.
    """
    Z = np.asarray(Z, dtype=float)
    M, d = Z.shape
    kbar = Z.sum(1).mean()
    denom = (kbar / d) * (1 - kbar / d)
    if M < 2 or denom == 0:
        return float("nan")
    s2 = M / (M - 1) * Z.mean(0) * (1 - Z.mean(0))
    return float(1 - s2.mean() / denom)


def leave_one_seed_out_subsets(ranks_by_model, imps_by_model, criterion, k, real_mask=None):
    """Selection matrix for Nogueira's Phi: the top-k subset of real features under
    `criterion` when each seed is left out in turn. The subsets share all but one seed
    pairwise, so Phi computed from them is a descriptive and optimistic index.

    ranks_by_model, imps_by_model: lists over models of (n_seeds, n_columns) arrays over
    every column of the run, null columns included. ESI is recomputed on all columns, so
    the RankCoV maximum includes the nulls as in Equation 3, and only then restricted to
    the real features given by real_mask. Needs at least three seeds.
    """
    n_seeds = ranks_by_model[0].shape[0]
    if n_seeds < 3:
        raise ValueError("leave-one-seed-out subsets need at least three seeds")
    real = (np.ones(ranks_by_model[0].shape[1], bool) if real_mask is None
            else np.asarray(real_mask, bool))
    Z = []
    for drop in range(n_seeds):
        keep = [i for i in range(n_seeds) if i != drop]
        E, SD, MAD, I = [], [], [], []
        for ra, im in zip(ranks_by_model, imps_by_model):
            r = ra[keep]
            E.append(esi(r)[0][real])
            disp = rank_dispersion(r[:, real])
            SD.append(disp["sd"])
            MAD.append(disp["mad"])
            I.append(im[keep][:, real].mean(0))
        sc = criterion_scores(*(np.column_stack(x) for x in (E, I, SD, MAD)))[criterion]
        chosen = set(budget_selection(sc, k))
        Z.append([f in chosen for f in range(len(sc))])
    return np.array(Z)


def stability_importance_correlation(stability, importance):
    """Spearman correlation across features between a stability score (higher = more
    stable; pass minus a dispersion) and importance. The features are not independent
    draws, so the p-value is descriptive. Returns (rho, p)."""
    r, p = sp_stats.spearmanr(stability, importance)
    return float(r), float(p)


# ---------------------------------------------------------------- SWEGE

def _centred_unit_ranks(V):
    r = sp_stats.rankdata(V, axis=1)
    r = r - r.mean(axis=1, keepdims=True)
    n = np.linalg.norm(r, axis=1, keepdims=True)
    return np.divide(r, n, out=np.zeros_like(r), where=n > 0)


def rank_agreement(vectors):
    """Equation 10 for one class, averaged over partners. vectors: list over K models of
    (n_samples, n_features) attributions. The per-sample Spearman correlation of two
    vectors is the dot product of their centred, unit-length rank vectors, so the pairs
    are computed in batch. Returns (n_samples, K): each model's mean correlation with
    the other K - 1 models."""
    R = [_centred_unit_ranks(np.asarray(v, float)) for v in vectors]
    K = len(R)
    A = np.zeros((R[0].shape[0], K))
    for i, j in itertools.combinations(range(K), 2):
        rho = np.einsum("ij,ij->i", R[i], R[j])
        A[:, i] += rho
        A[:, j] += rho
    return A / (K - 1)


def class_aligned_agreement(shap_by_model, probs_by_model, signed=True):
    """Equation 11. A_k(x) = sum_c pbar_c(x) * mean_{l != k} rho(phi_k^c(x), phi_l^c(x)).

    shap_by_model: list over K models of (n_samples, n_features, n_classes) signed SHAP.
    probs_by_model: list over K models of (n_samples, n_classes) probabilities.
    Explanations are compared class by class, so two models are always compared on the
    same output function; with signed=True the signs are kept. signed=False gives the
    class-aligned absolute variant.
    """
    pbar = np.mean([np.asarray(p, float) for p in probs_by_model], axis=0)
    A = 0.0
    for c in range(np.asarray(shap_by_model[0]).shape[2]):
        vecs = [np.asarray(s, float)[:, :, c] for s in shap_by_model]
        if not signed:
            vecs = [np.abs(v) for v in vecs]
        A = A + pbar[:, [c]] * rank_agreement(vecs)
    return A


def predicted_class_agreement(shap_by_model, probs_by_model):
    """Alternative definition: absolute attributions toward the class each model
    predicted. When two models predict different classes it compares explanations of
    two different output functions."""
    vecs = [np.abs(np.asarray(s, float)[np.arange(len(p)), :, np.asarray(p).argmax(1)])
            for s, p in zip(shap_by_model, probs_by_model)]
    return rank_agreement(vecs)


def class_mean_agreement(shap_by_model):
    """Alternative definition: absolute attributions averaged over classes."""
    return rank_agreement([np.abs(np.asarray(s, float)).mean(axis=2) for s in shap_by_model])


def swege_weights(agreement, probs_by_model, tau, ct):
    """Equations 12 and 13. Agreement of a model whose top probability is below ct is
    multiplied by that probability; the gated scores pass through a softmax with
    temperature tau. Returns (n_samples, K) weights."""
    mp = np.column_stack([np.asarray(p, float).max(axis=1) for p in probs_by_model])
    gated = np.where(mp < ct, agreement * mp, agreement)
    return softmax(gated / tau, axis=1)


def swege_predict(agreement, probs_by_model, tau, ct):
    """Equation 14. Weighted sum of member probabilities, then argmax.
    Returns (predictions, weights)."""
    w = swege_weights(agreement, probs_by_model, tau, ct)
    combined = sum(w[:, [k]] * np.asarray(p, float) for k, p in enumerate(probs_by_model))
    return combined.argmax(axis=1), w


def _macro_f1(y, pred):
    return f1_score(y, pred, average="macro", zero_division=0)


def tune_swege(agreement_val, probs_val, y_val, tau_grid=TAU_GRID, ct_grid=CT_GRID):
    """Equation 15. Grid search for (tau, ct) maximising Macro-F1 on the validation rows;
    the first pair reaching the maximum is kept. Test rows are not used.
    Returns (tau, ct, validation_macro_f1)."""
    best = (tau_grid[0], ct_grid[0], -1.0)
    for tau, ct in itertools.product(tau_grid, ct_grid):
        f = _macro_f1(y_val, swege_predict(agreement_val, probs_val, tau, ct)[0])
        if f > best[2]:
            best = (tau, ct, f)
    return best


def agreement_auroc(agreement, probs_by_model, y):
    """Area under the ROC curve of each member's agreement score for predicting whether
    that member's own prediction is correct, averaged over members with both outcomes."""
    vals = []
    for k, p in enumerate(probs_by_model):
        correct = (np.asarray(p).argmax(1) == np.asarray(y)).astype(int)
        if 0 < correct.sum() < len(correct):
            vals.append(roc_auc_score(correct, agreement[:, k]))
    return float(np.mean(vals)) if vals else float("nan")


def _logp(P):
    return np.log(np.clip(np.asarray(P, float), 1e-12, 1.0))


def _fit_temperature(P, y):
    lp = _logp(P)
    nll = lambda t: -log_softmax(lp / t, axis=1)[np.arange(len(y)), y].mean()
    return optimize.minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def ensemble_baselines(probs_val, y_val, probs_test, n_classes):
    """The seven baselines, each fitted or chosen on the validation rows.

      majority_vote        one vote per model; ties go to the class backed by the more
                           accurate models
      accuracy_weighted    probabilities weighted by validation accuracy
      probability_average  equal weights
      best_single_by_val   the member with the best validation Macro-F1
      stacking_lr          multinomial logistic regression on member log-probabilities
      calibrated_mixture   per-model temperature, then simplex weights minimising
                           validation log-loss
      learned_gating       per-model logistic classifier predicting correctness from top
                           probability, top-two margin and entropy; normalised into
                           per-sample weights
    Returns a dict of test predictions.
    """
    K = len(probs_val)
    y_val = np.asarray(y_val)
    acc = np.array([(np.asarray(p).argmax(1) == y_val).mean() for p in probs_val])
    f1v = np.array([_macro_f1(y_val, np.asarray(p).argmax(1)) for p in probs_val])
    n_te = len(probs_test[0])
    out = {}
    votes = np.zeros((n_te, n_classes))
    for k in range(K):
        votes[np.arange(n_te), np.asarray(probs_test[k]).argmax(1)] += 1 + 1e-3 * acc[k]
    out["majority_vote"] = votes.argmax(1)
    out["accuracy_weighted"] = sum(acc[k] / acc.sum() * np.asarray(probs_test[k])
                                   for k in range(K)).argmax(1)
    out["probability_average"] = np.mean(probs_test, axis=0).argmax(1)
    out["best_single_by_val"] = np.asarray(probs_test[int(f1v.argmax())]).argmax(1)
    st = LogisticRegression(max_iter=3000).fit(np.hstack([_logp(p) for p in probs_val]), y_val)
    out["stacking_lr"] = st.predict(np.hstack([_logp(p) for p in probs_test]))
    T = [_fit_temperature(probs_val[k], y_val) for k in range(K)]
    cal_va = [softmax(_logp(probs_val[k]) / T[k], axis=1) for k in range(K)]
    cal_te = [softmax(_logp(probs_test[k]) / T[k], axis=1) for k in range(K)]

    def mix_nll(z):
        w = softmax(z)
        mix = sum(w[k] * cal_va[k] for k in range(K))
        return -np.log(np.clip(mix[np.arange(len(y_val)), y_val], 1e-12, 1)).mean()

    w = softmax(optimize.minimize(mix_nll, np.zeros(K), method="Nelder-Mead",
                                  options={"maxiter": 2000}).x)
    out["calibrated_mixture"] = sum(w[k] * cal_te[k] for k in range(K)).argmax(1)

    def gate_features(p):
        p = np.asarray(p, float)
        ps = np.sort(p, axis=1)
        ent = -(np.clip(p, 1e-12, 1) * _logp(p)).sum(1)
        return np.column_stack([ps[:, -1], ps[:, -1] - ps[:, -2], ent])

    gw = []
    for k in range(K):
        yk = (np.asarray(probs_val[k]).argmax(1) == y_val).astype(int)
        if yk.min() == yk.max():
            gw.append(np.full(n_te, float(yk[0])))
            continue
        g = LogisticRegression(max_iter=2000).fit(gate_features(probs_val[k]), yk)
        gw.append(g.predict_proba(gate_features(probs_test[k]))[:, 1])
    gw = np.column_stack(gw) + 1e-9
    gw = gw / gw.sum(1, keepdims=True)
    out["learned_gating"] = sum(gw[:, [k]] * np.asarray(probs_test[k])
                                for k in range(K)).argmax(1)
    return out


# ---------------------------------------------------------------- SAFE

def safe_validate(per_seed_scores, dvt=DVT, cov_margin=COV_MARGIN, seeds=SEEDS):
    """SAFE deployment-stability check over training seeds.

    Condition A: coefficient of variation across seeds (sample SD, ddof=1) <= cov_margin.
    Condition B: no seed below the deployment viability threshold dvt.
    """
    a = np.asarray(per_seed_scores, dtype=float)
    if len(a) != len(seeds) or len(a) < 5:
        raise ValueError("SAFE needs at least five scores and one per seed; pass seeds= "
                         "when the seeds differ from SEEDS")
    mu, sd = a.mean(), a.std(ddof=1)
    cov = sd / mu if mu > 0 else np.inf
    failures = [seeds[i] for i, v in enumerate(a) if v < dvt]
    return {"mean": float(mu), "std": float(sd), "cov_pct": float(cov * 100.0),
            "worst": float(a.min()), "worst_seed": seeds[int(np.argmin(a))],
            "catastrophic_failures": len(failures),
            "condition_a_stability": bool(cov <= cov_margin),
            "condition_b_safety": not failures,
            "validated": bool(cov <= cov_margin and not failures)}
