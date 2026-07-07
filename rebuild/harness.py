# Shared backtest plumbing: point-in-time universe, cost model, a reserved 2024+
# holdout the book refuses to touch until the final run, and the net-of-cost evaluator.
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
sys.path.insert(0, "newcycle")
import featlab as fl

# price/volume substrate (days x stocks)
C, O, R, V, DV = fl.Cn, fl.On, fl.Rn, fl.Vn, fl.DVn
idx, syms, rebs = fl.idx, fl.syms, fl.rebs
n, S = C.shape
YR = np.asarray(fl.YR)
rm, rstd = fl.roll_mean, fl.roll_std

DEV_YEARS = list(range(2016, 2024))         # 2016-2023: used for development
HOLDOUT_YEARS = list(range(2024, 2027))     # 2024-2026: reserved, evaluated once


def sd(a, b):
    """Safe divide: a / b, returning NaN where b is ~0."""
    return a / np.where(np.abs(b) > 1e-12, b, np.nan)


# daily log returns and 63-day volatility (used for inverse-vol weighting)
dlog = np.log(np.clip(C, 1e-6, None)) - np.log(np.clip(fl.shift(C, 1), 1e-6, None))
rv63 = rstd(dlog, 63)

# trailing dollar volume and the point-in-time tradable universe (sub-$5 names)
dvol = pd.DataFrame(DV, index=idx).rolling(63, min_periods=50).median().to_numpy()
uni = np.isfinite(C) & (R >= 1.0) & (R < 5.0) & (dvol >= 5e5)
U = {t: np.where(uni[t])[0] for t in rebs}

# forward-filled close so a 21-day-ahead price still exists across small gaps
Cff = pd.DataFrame(C, index=idx).ffill(limit=26).to_numpy()


def fwd21(t):
    """Next-21-trading-day return for every stock, entered at the t+1 open.

    Capped at -100% so a delisting can't produce a return below -1.
    """
    entry = O[t + 1]
    exit_ = Cff[t + 21]
    valid = np.isfinite(entry) & (entry > 0) & np.isfinite(exit_) & (exit_ > 0)
    r = np.where(valid, exit_ / np.where(entry > 0, entry, np.nan) - 1.0, np.nan)
    return np.where(r < -0.5, -1.0, r)


def sample(year_lo=2012, year_hi=2026, min_names=60):
    """Return (groups[(t,s)], rawf[list], yrg[list]) for rebalances in [year_lo, year_hi]."""
    groups, rawf, yrg = [], [], []
    for i, t in enumerate(rebs):
        if not (year_lo <= int(YR[i]) <= year_hi):
            continue
        s = U[t]
        if len(s) < min_names:
            continue
        groups.append((t, s))
        rawf.append(fwd21(t)[s])
        yrg.append(int(YR[i]))
    return groups, rawf, yrg


def cost_perside(price, level="real"):
    """Per-side trading cost as a fraction of notional.

    A number is used as-is; 'real' models a sub-$5 half-spread (~1 cent) plus
    10 bps of impact, floored at 20 bps and capped at 4%.
    """
    if isinstance(level, (int, float)):
        return float(level)
    half_spread = np.clip(0.01 / np.clip(price, 0.5, None), 0.002, 0.04)
    return half_spread + 0.001


def capw(iv, cap=0.06):
    """Normalize weights to sum to 1, capping each name at `cap` and spilling the excess."""
    w = iv / iv.sum()
    for _ in range(50):
        over = w > cap
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over
        if under.any():
            w[under] += excess * w[under] / w[under].sum()
    return w / w.sum()


def book(score, groups, rawf, yrg, topn=30, weighting="invvol", perside="real",
         exclude=None, years=None, allow_holdout=False):
    """Build a long-only top-N book and return its net-of-cost performance.

    `score[gi]` holds the per-name scores for group gi's universe. Refuses to run
    on the reserved holdout years unless allow_holdout is explicitly set.
    """
    if years is None:
        years = DEV_YEARS
    if (not allow_holdout) and any(y in HOLDOUT_YEARS for y in years):
        raise RuntimeError("HOLDOUT is reserved. Pass allow_holdout=True only for the final one-shot evaluation.")

    rets, yrs, caps = [], [], []
    prevw = {}
    drops = 0
    for gi, (t, s) in enumerate(groups):
        if yrg[gi] not in years:
            continue
        sc = score[gi]
        if not np.isfinite(sc).any():
            continue

        # take the top-N by score, skipping any names flagged for exclusion
        order = np.argsort(-np.where(np.isfinite(sc), sc, -9))
        keep = []
        for j in order:
            if exclude is not None and exclude[t, s[j]]:
                drops += 1
                continue
            keep.append(j)
            if len(keep) >= topn:
                break
        keep = np.array(keep)
        names = s[keep]
        pr = R[t, names]

        # position weights
        if weighting == "invvol":
            w = capw(1.0 / np.clip(rv63[t, names], 0.02, None))
        elif weighting == "score":
            w = capw(np.clip(sc[keep] - sc[keep].min() + 1e-6, 1e-6, None))
        else:
            w = np.full(len(keep), 1.0 / len(keep))   # equal weight

        # net return = weighted forward return minus turnover * per-side cost
        f = np.nan_to_num(rawf[gi][keep], nan=0.0)
        ps = cost_perside(pr, perside)
        wd = {}
        for nm, wt in zip(names, w):
            wd[int(nm)] = wt
        turnover = 0.0
        for k in set(wd) | set(prevw):
            turnover += abs(wd.get(k, 0) - prevw.get(k, 0))
        gcost = float(turnover * np.mean(ps))
        rets.append(float(np.sum(w * f)) - gcost)
        yrs.append(yrg[gi])
        prevw = wd

        # crude capacity proxy from average daily volume
        caps.append(float(np.min(0.06 ** -1 * 0.01 * dvol[t, names] * 21)))

    rets = np.array(rets)
    yrs = np.array(yrs)
    if len(rets) == 0:
        return None
    eq = np.cumprod(1 + rets)
    dd = eq / np.maximum.accumulate(eq) - 1

    by_year = {}
    for y in sorted(set(yrs)):
        by_year[y] = float(np.prod(1 + rets[yrs == y]) - 1)

    return dict(
        total=eq[-1] - 1,
        ann=eq[-1] ** (12 / len(rets)) - 1,
        sharpe=rets.mean() / (rets.std() + 1e-9) * np.sqrt(12),
        maxDD=dd.min(),
        n=len(rets),
        drops=drops,
        by=by_year,
        cap=float(np.median(caps)) if caps else np.nan,
    )
