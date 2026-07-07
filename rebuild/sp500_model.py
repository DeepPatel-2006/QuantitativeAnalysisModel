# S&P-500 book. Ranks a top-500-by-cap universe with the shared GBM (63-day target) and forms a
# long-only top-50 and a market-neutral long/short. Costs at 5 bps per side; 2024+ is left untouched.
# Market cap stands in for exact index membership, which we don't have point-in-time.
import sys
import warnings

import numpy as np
import lightgbm as lgb

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
sys.path.insert(0, "rebuild")
sys.path.insert(0, "newcycle")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import best_model as BM
import featlab as fl

H = BM.H
F = BM.F
NAMES = BM.NAMES
P = BM.P
MCAP = BM.MCAP
R = H.R
dvol = H.dvol
rebs = H.rebs
YR = np.asarray(fl.YR)
n, S = H.n, H.S
PS = 0.0005                                       # 5 bps per side, large-cap


def fwd_h(t, h):
    """h-day-ahead return entered at the t+1 open, capped at -100% (delisting-safe)."""
    if t + h >= n:
        return np.full(S, np.nan)
    entry = H.O[t + 1]
    exit_ = H.Cff[t + h]
    valid = np.isfinite(entry) & (entry > 0) & np.isfinite(exit_) & (exit_ > 0)
    r = np.where(valid, exit_ / np.where(entry > 0, entry, np.nan) - 1.0, np.nan)
    return np.where(r < -0.5, -1.0, r)


# S&P-500 proxy: the top 500 liquid names by market cap at each rebalance
SP = np.zeros((n, S), bool)
for t in rebs:
    mc = MCAP[t].copy()
    valid = np.where(np.isfinite(mc) & (R[t] > 1) & (dvol[t] >= 5e6))[0]
    if len(valid) > 500:
        SP[t, valid[np.argsort(-mc[valid])[:500]]] = True
    else:
        SP[t, valid] = True

# development rebalances (2012-2023); 2024+ stays untouched here
groups, rawf, f63, yrg = [], [], [], []
for i, t in enumerate(rebs):
    if not (2012 <= int(YR[i]) <= 2023):
        continue
    s = np.where(SP[t])[0]
    if len(s) < 100:
        continue
    groups.append((t, s))
    rawf.append(H.fwd21(t)[s])
    f63.append(fwd_h(t, 63)[s])
    yrg.append(int(YR[i]))
print(f"S&P-500 proxy: {len(groups)} rebalances, ~{int(np.mean([len(s) for _, s in groups]))} names/date")

feature_rows, yr_parts, grp_parts = [], [], []
for gi, (t, s) in enumerate(groups):
    feature_rows.append(np.column_stack([F[k][t, s] for k in NAMES]))
    yr_parts.append(np.full(len(s), yrg[gi]))
    grp_parts.append(np.full(len(s), gi))
X = np.vstack(feature_rows)
yr = np.concatenate(yr_parts)
grp = np.concatenate(grp_parts)

# target = within-rebalance rank of the forward 63-day return
yk = np.full(len(yr), np.nan)
for gi in range(len(groups)):
    m = grp == gi
    y = f63[gi] - np.nanmean(f63[gi])
    order = np.argsort(np.argsort(np.nan_to_num(y, nan=-9)))
    yk[m] = (order + 1) / m.sum()

# walk forward: predict each year using only earlier years
pred = np.full(len(yr), np.nan)
for Y in H.DEV_YEARS:
    tr = yr < Y
    te = yr == Y
    if tr.sum() < 3000 or te.sum() == 0:
        continue
    mdl = lgb.train(P, lgb.Dataset(X[tr], yk[tr]), num_boost_round=300)
    pred[te] = mdl.predict(X[te])
sc = [pred[grp == gi] for gi in range(len(groups))]

# rank information coefficient vs the realized forward return, 2016 onward
ics = []
for gi in range(len(groups)):
    if yrg[gi] < 2016:
        continue
    yv = rawf[gi] - np.nanmean(rawf[gi])
    ok = np.isfinite(sc[gi]) & np.isfinite(yv)
    if ok.sum() < 50:
        continue
    a = np.argsort(np.argsort(sc[gi][ok])).astype(float)
    b = np.argsort(np.argsort(yv[ok])).astype(float)
    a -= a.mean()
    b -= b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    if d > 0:
        ics.append((a @ b) / d)
IC = float(np.mean(ics))

rv = BM.F["rv_63"]
beta = BM.F["beta_126"]


def iv(t, names):
    """Inverse-volatility weights (capped) for a set of names at rebalance t."""
    return H.capw(1.0 / np.clip(rv[t, names], 0.02, None))


def book_long(topn):
    """Long-only top-N inverse-vol book; returns (net ann, Sharpe, maxDD)."""
    rets, prevw = [], {}
    for gi in range(len(groups)):
        if yrg[gi] < 2016:
            continue
        t, s = groups[gi]
        sci = sc[gi]
        order = np.argsort(-np.where(np.isfinite(sci), sci, -9))[:topn]
        names = s[order]
        w = iv(t, names)
        f = np.nan_to_num(rawf[gi][order], nan=0.0)
        wd = {}
        for name_id, weight in zip(names, w):
            wd[int(name_id)] = weight
        dturn = 0.0
        for k in set(wd) | set(prevw):
            dturn += abs(wd.get(k, 0) - prevw.get(k, 0))
        rets.append(float(np.sum(w * f)) - dturn * PS)
        prevw = wd
    rets = np.array(rets)
    eq = np.cumprod(1 + rets)
    dd = eq / np.maximum.accumulate(eq) - 1
    return eq[-1] ** (12 / len(rets)) - 1, rets.mean() / (rets.std() + 1e-9) * np.sqrt(12), dd.min()


def book_ls(nn):
    """Market-neutral long-top-N / short-bottom-N book; returns (net ann, Sharpe, maxDD, net beta)."""
    rets, pL, pS, bnet = [], {}, {}, []
    for gi in range(len(groups)):
        if yrg[gi] < 2016:
            continue
        t, s = groups[gi]
        sci = sc[gi]
        order = np.argsort(-np.where(np.isfinite(sci), sci, -9))
        ln = s[order[:nn]]
        sn = s[order[-nn:]]
        wl = iv(t, ln)
        ws = iv(t, sn)
        fl_ = np.nan_to_num(rawf[gi][order[:nn]], nan=0.0)
        fs = np.nan_to_num(rawf[gi][order[-nn:]], nan=0.0)
        wdL, wdS = {}, {}
        for name_id, weight in zip(ln, wl):
            wdL[int(name_id)] = weight
        for name_id, weight in zip(sn, ws):
            wdS[int(name_id)] = weight
        cL = 0.0
        for k in set(wdL) | set(pL):
            cL += abs(wdL.get(k, 0) - pL.get(k, 0))
        cS = 0.0
        for k in set(wdS) | set(pS):
            cS += abs(wdS.get(k, 0) - pS.get(k, 0))
        cL *= PS
        cS *= PS
        rets.append(float(np.sum(wl * fl_)) - float(np.sum(ws * fs)) - cL - cS)
        bnet.append(float(np.nansum(wl * np.nan_to_num(beta[t, ln]))) - float(np.nansum(ws * np.nan_to_num(beta[t, sn]))))
        pL, pS = wdL, wdS
    rets = np.array(rets)
    eq = np.cumprod(1 + rets)
    dd = eq / np.maximum.accumulate(eq) - 1
    return eq[-1] ** (12 / len(rets)) - 1, rets.mean() / (rets.std() + 1e-9) * np.sqrt(12), dd.min(), float(np.mean(bnet))


if __name__ == "__main__":
    print("S&P-500 book - 49 features, 63-day target, 2016-2023")
    print(f"  IC {IC:+.4f}")
    a, sh, md = book_long(50)
    print(f"  long-only top-50      net ann {a:+6.1%}  Sharpe {sh:.2f}  maxDD {md:+5.0%}")
    for nn in (30, 50):
        a, sh, md, bn = book_ls(nn)
        print(f"  long/short top/bot{nn:<3d} net ann {a:+6.1%}  Sharpe {sh:.2f}  maxDD {md:+5.0%}  (net beta {bn:+.2f})")
