"""
Combinatorial Purged Cross-Validation (Lopez de Prado, AFML ch. 7 & 12).

Why this and not another train/test split: a single split gives ONE backtest path,
so "it worked out-of-sample" is one draw from a distribution nobody has seen. CPCV
splits the sample into N groups, uses every combination of k of them as test, and
reassembles the held-out pieces into phi = C(N,k)*k/N distinct backtest paths. The
output is a DISTRIBUTION of CAGR/Sharpe/drawdown, which is what "does this survive"
actually means.

What is being cross-validated here is the PARAMETER SELECTION step. The rules
themselves are not re-estimated per fold -- the fitting in this project was choosing
one config out of a sweep, so that is exactly what each fold must redo using only
its training data.

Purging and embargo are not optional decoration:
  PURGE   -- an indicator dated t reads up to 252 prior closes (the vol percentile
             rank window). A training day within 252 days of a test block was
             computed from bars that overlap the test period, so it leaks. Dropped.
  EMBARGO -- serial correlation means the days immediately AFTER a test block still
             carry its information. A further 1% of the sample is dropped there.

Also computes:
  PBO  -- probability of backtest overfitting via CSCV (AFML ch. 11): how often the
          config that looks best in-sample lands in the bottom half out-of-sample.
  DSR  -- deflated Sharpe ratio (Bailey & Lopez de Prado): the selected Sharpe,
          discounted for the number of trials, the skew and the kurtosis of returns.
"""

import itertools
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy import stats

from data import load_all
from engine import run_weights
from strategy import build_features
import strategy2
from final import PARAMS, START

TRADING_DAYS = 252
N_GROUPS = 12          # ~1.5 years per group over the 17.5-year sample
K_TEST = 2             # C(12,2)=66 splits -> phi = 66*2/12 = 11 paths
PURGE_DAYS = 252       # longest indicator lookback (252-day percentile rank)
EMBARGO_PCT = 0.01
N_TRIALS_RUN = 110_000  # backtests actually run while building this strategy

# The candidate universe each fold gets to choose from. Same axes stage 8 used.
AXES = {
    "trend_n": [90, 100, 110, 125],
    "prox_thr": [0.94, 0.95, 0.96, 0.97],
    "mom_n": [45, 60, 90],
    "vol_max": [0.65, 0.75],
    "rsi_max": [75, None],
    "confirm_up": [4, 5, 6, 7],
    "cb_vol_pct": [0.85, 0.90],
    "tecl_w": [0.70, 0.75, 0.80],
}
FIXED = dict(
    trend_buffer=0.0, prox_n=60, mom_thr=0.0, vol_n=20, abs_vol_max=None,
    vix_max=None, require_slope=True, er_min=None, er_cash=None, rsi_n=14,
    macd_pos=False, confirm_style="sym", cb_drop=None, cb_drop_n=10, cb_vix=None,
    crash_mom_thr=None, sizing="fixed", target_vol=None, max_leverage=1.0,
    min_weight=0.0, xlk_w=1.0,
)

_G = {}


def _init():
    prices, returns = load_all()
    _G["returns"] = returns
    _G["f"] = build_features(prices, "XLK")


def _one(p):
    """Daily net return series for one config, on the common calendar."""
    try:
        w = strategy2.vol_target_weights(_G["f"], p, _G["returns"])
        bt = run_weights(_G["returns"], w, start=START)
        return bt["ret"].astype(np.float32)
    except Exception:
        return None


def candidate_matrix():
    """Backtest every candidate ONCE; folds then just slice the result.

    Legitimate because the rules are not re-estimated per fold -- only the choice
    among configs is, and that choice is made purely on training-fold days.
    """
    keys = list(AXES)
    combos = [dict(FIXED, **dict(zip(keys, c))) for c in itertools.product(*AXES.values())]
    print(f"backtesting {len(combos)} candidate configs...")
    with mp.Pool(max(1, mp.cpu_count() - 2), initializer=_init) as pool:
        series = pool.map(_one, combos, chunksize=32)
    keep = [(p, s) for p, s in zip(combos, series) if s is not None]
    params = [p for p, _ in keep]
    R = pd.concat([s for _, s in keep], axis=1)
    R.columns = range(len(keep))
    print(f"  -> {R.shape[1]} configs x {R.shape[0]} days")
    return params, R


# ------------------------------------------------------------------ CPCV
def group_bounds(n_obs, n_groups):
    edges = np.linspace(0, n_obs, n_groups + 1).astype(int)
    return [(edges[i], edges[i + 1]) for i in range(n_groups)]


def train_mask(n_obs, test_groups, groups, purge, embargo):
    """Training days: everything outside the test blocks, minus purge and embargo."""
    m = np.ones(n_obs, dtype=bool)
    for g in test_groups:
        a, b = groups[g]
        m[a:b] = False                                  # the test block itself
        m[max(0, a - purge):a] = False                  # purge before
        m[b:min(n_obs, b + embargo)] = False            # embargo after
    return m


def sharpe(r, rf):
    """Annualised Sharpe on excess return, per column of r (configs)."""
    ex = r - (rf[:, None] if r.ndim == 2 else rf)
    sd = ex.std(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, ex.mean(axis=0) / sd * np.sqrt(TRADING_DAYS), -np.inf)


def select_score(r_train, rf_train, criterion):
    """Score every config on a training fold.

    'sharpe'  -- the textbook CPCV criterion.
    'calmar'  -- what this project ACTUALLY selected on: Calmar, with a hard
                 penalty for breaching the -30% drawdown limit. Cross-validating
                 a criterion you never used answers the wrong question, so both
                 are reported.
    """
    if criterion == "sharpe":
        return sharpe(r_train, rf_train)
    eq = np.cumprod(1 + r_train, axis=0)
    dd = (eq / np.maximum.accumulate(eq, axis=0) - 1).min(axis=0)
    yrs = len(r_train) / TRADING_DAYS
    cagr = eq[-1] ** (1 / yrs) - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        calmar = np.where(dd < 0, cagr / np.abs(dd), -np.inf)
    return np.where(dd < -0.30, calmar - 1.0, calmar)


def run_cpcv(R, rf, params, criterion="sharpe"):
    n_obs, n_cfg = R.shape
    groups = group_bounds(n_obs, N_GROUPS)
    embargo = int(EMBARGO_PCT * n_obs)
    Rv, rfv = R.values, rf.values

    splits = list(itertools.combinations(range(N_GROUPS), K_TEST))
    n_paths = len(splits) * K_TEST // N_GROUPS
    print(f"\nCPCV [{criterion}]: {N_GROUPS} groups, k={K_TEST} -> {len(splits)} splits, "
          f"{n_paths} reassembled paths")
    print(f"      purge {PURGE_DAYS}d, embargo {embargo}d")

    picks = {g: [] for g in range(N_GROUPS)}
    train_frac = []
    for test_groups in splits:
        tm = train_mask(n_obs, test_groups, groups, PURGE_DAYS, embargo)
        train_frac.append(tm.mean())
        s = select_score(Rv[tm], rfv[tm], criterion)
        best = int(np.argmax(s))
        for g in test_groups:
            picks[g].append(best)

    print(f"      training days retained: {np.mean(train_frac):.1%} of sample")

    # Reassemble: group g was a test block in exactly C(N-1,k-1) splits, so its
    # j-th selection feeds path j. Each path then covers the sample end to end.
    paths = []
    for j in range(n_paths):
        r = np.full(n_obs, np.nan, dtype=float)
        for g in range(N_GROUPS):
            a, b = groups[g]
            r[a:b] = Rv[a:b, picks[g][j]]
        paths.append(r)
    return np.array(paths), picks, groups


def path_metrics(paths, rf, index):
    rows = []
    for i, r in enumerate(paths):
        eq = np.cumprod(1 + r)
        yrs = len(r) / TRADING_DAYS
        ex = r - rf.values
        rows.append({
            "path": i + 1,
            "CAGR": eq[-1] ** (1 / yrs) - 1,
            "maxDD": (eq / np.maximum.accumulate(eq) - 1).min(),
            "Sharpe": ex.mean() / ex.std() * np.sqrt(TRADING_DAYS),
            "vol": r.std() * np.sqrt(TRADING_DAYS),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ PBO / DSR
def pbo_cscv(R, rf, n_blocks=16):
    """Probability of backtest overfitting (AFML ch. 11).

    Split the sample into S blocks; for every way of choosing S/2 blocks as the
    in-sample half, take the config with the best IS Sharpe and find its RANK in
    the complementary out-of-sample half. PBO = P(that rank lands in the bottom
    half). A genuine edge should keep its rank; an overfit one should not.
    """
    n_obs, n_cfg = R.shape
    edges = np.linspace(0, n_obs, n_blocks + 1).astype(int)
    blocks = [slice(edges[i], edges[i + 1]) for i in range(n_blocks)]
    Rv, rfv = R.values.astype(np.float64), rf.values.astype(np.float64)

    # per-block sufficient statistics so each combination costs O(n_cfg)
    ex = Rv - rfv[:, None]
    n_b = np.array([b.stop - b.start for b in blocks])
    s1 = np.stack([ex[b].sum(axis=0) for b in blocks])
    s2 = np.stack([(ex[b] ** 2).sum(axis=0) for b in blocks])

    def sr(idx):
        n = n_b[idx].sum()
        m = s1[idx].sum(axis=0) / n
        var = s2[idx].sum(axis=0) / n - m ** 2
        sd = np.sqrt(np.maximum(var, 1e-18))
        return m / sd * np.sqrt(TRADING_DAYS)

    combos = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    logits, below = [], 0
    for c in combos:
        is_idx = np.array(c)
        oos_idx = np.array([i for i in range(n_blocks) if i not in set(c)])
        best = int(np.argmax(sr(is_idx)))
        oos = sr(oos_idx)
        rank = stats.rankdata(oos)[best] / (n_cfg + 1)   # 1.0 = best OOS
        below += rank < 0.5
        logits.append(np.log(rank / (1 - rank)))
    return below / len(combos), np.array(logits), len(combos)


def deflated_sharpe(r_excess, n_trials, var_sr_trials):
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014).

    Discounts an observed Sharpe by the Sharpe you would expect the BEST of
    n_trials random strategies to show, then adjusts for non-normal returns.
    """
    r = r_excess
    T = len(r)
    sr = r.mean() / r.std() * np.sqrt(TRADING_DAYS)      # on EXCESS return
    sr_d = sr / np.sqrt(TRADING_DAYS)                    # per-period
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)

    euler = 0.5772156649
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
    sr0 = np.sqrt(var_sr_trials) * ((1 - euler) * z1 + euler * z2)   # per-period

    denom = np.sqrt(1 - g3 * sr_d + (g4 - 1) / 4 * sr_d ** 2)
    dsr = stats.norm.cdf((sr_d - sr0) * np.sqrt(T - 1) / denom)
    return sr, sr0 * np.sqrt(TRADING_DAYS), dsr, g3, g4


if __name__ == "__main__":
    prices, returns = load_all()
    params, R = candidate_matrix()
    rf = returns["BIL"].reindex(R.index).fillna(0.0).astype(np.float32)

    results = {}
    for crit in ("sharpe", "calmar"):
        paths, picks, groups = run_cpcv(R, rf, params, criterion=crit)
        pm = path_metrics(paths, rf, R.index)
        results[crit] = (pm, picks)

        print("\n" + "=" * 78)
        print(f"CPCV PATH DISTRIBUTION -- selection criterion: {crit.upper()}")
        print("(each path = the sample reassembled from held-out blocks, config")
        print(" re-selected per fold using training data only)")
        print("=" * 78)
        print(pm.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
        d = pm[["CAGR", "maxDD", "Sharpe"]].describe(
            percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
        print("\nsummary across paths:")
        print(d.to_string(float_format=lambda v: f"{v:,.3f}"))
        print(f"\n  paths meeting the 30% CAGR target : "
              f"{(pm.CAGR >= 0.30).sum()}/{len(pm)}")
        print(f"  paths keeping drawdown inside 30% : "
              f"{(pm.maxDD >= -0.30).sum()}/{len(pm)}")
        print(f"  paths meeting BOTH                : "
              f"{((pm.CAGR >= 0.30) & (pm.maxDD >= -0.30)).sum()}/{len(pm)}")

    pm, picks = results["calmar"]
    sel = pd.Series([params[c] for g in picks for c in picks[g]])
    print("\nhow often each fold re-selected the locked values [calmar criterion]:")
    for k in AXES:
        vc = pd.Series([p[k] for p in sel]).value_counts(normalize=True, dropna=False)
        top = vc.index[0]
        print(f"  {k:<12} most-picked={str(top):<6} ({vc.iloc[0]:.0%})   "
              f"locked={str(PARAMS[k]):<6}"
              f"{'  <-- match' if top == PARAMS[k] or (pd.isna(top) and PARAMS[k] is None) else ''}")

    print("\n" + "=" * 78)
    print("PBO  --  probability of backtest overfitting (CSCV)")
    print("=" * 78)
    pbo, logits, n_combo = pbo_cscv(R, rf)
    print(f"  {n_combo} in/out block combinations over {R.shape[1]} candidate configs")
    print(f"  PBO = {pbo:.1%}   (below 50% = the IS winner tends to stay good OOS;")
    print(f"                     near/above 50% = selection is noise-driven)")
    print(f"  median logit = {np.median(logits):+.3f}  (positive is good)")

    print("\n" + "=" * 78)
    print("DEFLATED SHARPE RATIO  --  discounted for multiple testing")
    print("=" * 78)
    # variance of Sharpe across the trials actually explored
    sr_all = sharpe(R.values, rf.values)
    var_sr = np.var(sr_all[np.isfinite(sr_all)] / np.sqrt(TRADING_DAYS))

    w = strategy2.vol_target_weights(build_features(prices, "XLK"), PARAMS, returns)
    bt = run_weights(returns, w, start=START)
    r_final = (bt["ret"] - returns["BIL"].reindex(bt.index).fillna(0.0)).values
    for n_tr in (R.shape[1], N_TRIALS_RUN):
        sr, sr0, dsr, g3, g4 = deflated_sharpe(r_final, n_tr, var_sr)
        print(f"  trials={n_tr:>7,}   SR={sr:.3f}   expected-max-SR under null={sr0:.3f}   "
              f"DSR={dsr:.5f}")
    print(f"  return skew={g3:+.2f}  kurtosis={g4:.2f}  "
          f"(DSR > 0.95 = significant after deflation)")

    out = pd.concat([results[c][0].assign(criterion=c) for c in results], ignore_index=True)
    out.to_csv("results/cpcv_paths.csv", index=False)
    print("\nwrote results/cpcv_paths.csv")
