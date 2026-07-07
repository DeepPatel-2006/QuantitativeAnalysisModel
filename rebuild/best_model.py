"""
Cross-sectional feature construction and the gradient-boosted ranker.

Importing this module builds the feature dictionary `F` (one days-by-stocks array
per signal) and exposes the LightGBM config `P`, the feature order `NAMES`, and a
market-cap grid `MCAP`. Running it as a script backtests the top-30 book on the
development years.

Feature families: price/risk, path-shape, fundamentals, peer-relative, and
multi-horizon trend. Everything is point-in-time (no look-ahead).
"""
import sys
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
sys.path.insert(0, "rebuild")
sys.path.insert(0, "newcycle")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import harness as H
import featlab as fl
import s2_build_features as s2


# substrate and helpers
C, O, V, R = fl.Cn, fl.On, fl.Vn, fl.Rn      # adjusted close, adjusted open, volume, raw close
idx, syms, rebs = fl.idx, fl.syms, fl.rebs   # dates, tickers, rebalance-day indices
YR = np.asarray(fl.YR)                        # calendar year of each rebalance
n, S = C.shape

rm, rstd = fl.roll_mean, fl.roll_std          # rolling mean / std along the time axis
dvol = H.dvol                                 # trailing dollar volume


def sd(a, b):
    """Safe divide: a / b, returning NaN where b is ~0."""
    return a / np.where(np.abs(b) > 1e-12, b, np.nan)


def rext(a, w, kind):
    """Rolling-window extreme over the last w days (kind = 'max' or 'min')."""
    return s2.roll_extreme(a, w, kind)


# daily simple and log returns
ret = C / fl.shift(C, 1) - 1.0
dlog = np.log(np.clip(C, 1e-6, None)) - np.log(np.clip(fl.shift(C, 1), 1e-6, None))

# equal-weight market proxy (liquid $1-50 names) and rolling 126-day market beta
mkt = np.full(n, np.nan)
for t in range(n):
    if np.isfinite(ret[t]).any():
        mkt[t] = np.nanmean(ret[t, (R[t] >= 1) & (R[t] < 50)])
mkt = mkt[:, None]
beta = (rm(ret * mkt, 126) - rm(ret, 126) * rm(mkt, 126)) / \
    np.clip(rm(mkt * mkt, 126) - rm(mkt, 126) ** 2, 1e-12, None)

# first three moments of the 63-day return distribution (used for skew)
m1 = rm(ret, 63)
m2 = rm(ret * ret, 63) - m1 * m1
m3 = rm(ret ** 3, 63) - 3 * m1 * rm(ret * ret, 63) + 2 * m1 ** 3


# price / risk / momentum and path-shape features
rv63 = rstd(dlog, 63)
dist252 = sd(C, rext(C, 252, "max")) - 1              # distance below the 52-week high
ret126 = sd(fl.shift(C, 21), fl.shift(C, 126)) - 1    # 12-1 momentum (skips the last month)
downsev = -rm(np.minimum(ret, 0.0), 63)               # average severity of down-days
gapf = rm((np.abs(sd(O, fl.shift(C, 1)) - 1) > 0.03).astype(float), 63)   # frequency of >3% gaps
ddf = rm((C < 0.9 * rext(C, 63, "max")).astype(float), 63)                # frequency in >10% drawdown
bounce = sd(C, rext(C, 63, "min")) - 1                # distance above the 3-month low

F = {
    "rv_63": rv63,
    "rv_126": rstd(dlog, 126),
    "idiovol_63": rstd(ret - beta * mkt, 63),
    "MAX_21": rext(ret, 21, "max"),
    "skew_63": m3 / np.clip(m2, 1e-12, None) ** 1.5,
    "beta_126": beta,
    "dist_252h": dist252,
    "ret_126": ret126,
    "ret126_21": ret126 - (sd(C, fl.shift(C, 21)) - 1),
    "pctup_252": rm((ret > 0).astype(np.float32), 252),
    "price": R,
    "log_dvol": np.log(np.clip(dvol, 1, None)),
    "amihud_21": np.log1p(rm(np.abs(ret) / np.clip(dvol, 1e4, None), 21)),
    "downday_sev_63": downsev,
    "gap_freq_63": gapf,
    "drawdown_freq_63": ddf,
    "bounce_off_low_63": bounce,
    "at_high_flag": (dist252 > -0.02).astype(float),   # near but not quite at the high
}


# fundamentals: point-in-time SEC panel scattered onto the grid
fp = pd.read_parquet("data/newcycle/fund_panel_pit.parquet")
fp["signal_date"] = pd.to_datetime(fp["signal_date"])
date_ix = {pd.Timestamp(d).normalize(): i for i, d in enumerate(idx)}
sym_ix = {tk: j for j, tk in enumerate(syms)}
fp["t"] = fp["signal_date"].map(lambda d: date_ix.get(pd.Timestamp(d).normalize(), -1))
fp["gid"] = fp["symbol"].map(lambda s: sym_ix.get(str(s), -1))
fp = fp[(fp.t >= 0) & (fp.gid >= 0)]

# year-over-year share growth (issuance), via a symbol-by-date pivot
sh = "EntityCommonStockSharesOutstanding"
piv = fp.pivot_table(index="signal_date", columns="symbol", values=sh, aggfunc="last").sort_index()
issuance = (piv / piv.shift(12) - 1.0).stack().rename("issuance").reset_index()
fp = fp.merge(issuance, on=["signal_date", "symbol"], how="left")

ta, ga = fp.t.to_numpy(), fp.gid.to_numpy()
mc = R[ta, ga] * fp[sh].to_numpy()            # market cap at each filing


def scat(v):
    """Scatter a per-filing fundamental value onto a (days, stocks) NaN grid."""
    M = np.full((n, S), np.nan)
    M[ta, ga] = np.asarray(v, float)
    return M


A = fp["Assets"]
NI = fp["NetIncomeLoss"]
OCF = fp["NetCashProvidedByUsedInOperatingActivities"]
GP = fp["GrossProfit"]
REVv = fp["Revenues"]
EQ = fp["StockholdersEquity"]
LI = fp["Liabilities"]
CASH = fp["CashAndCashEquivalentsAtCarryingValue"]

F.update({
    "f_ROA": scat(sd(NI, A)),
    "f_OCF_A": scat(sd(OCF, A)),
    "f_GP_A": scat(sd(GP, A)),
    "f_EY": scat(sd(NI.to_numpy(), mc)),
    "f_BM": scat(sd(EQ.to_numpy(), mc)),
    "f_SP": scat(sd(REVv.to_numpy(), mc)),
    "f_issuance": scat(fp["issuance"].to_numpy()),
    "f_log_mktcap": scat(np.log(np.clip(mc, 1, None))),
    "f_log_assets": scat(np.log(np.clip(A.to_numpy(), 1, None))),
    "f_cash_ratio": scat(sd(CASH, A)),
    "f_leverage": scat(sd(LI, A)),
    "f_junk": scat(-((EQ < 0).astype(float).to_numpy() + (sd(NI, A) < 0).astype(float).to_numpy())),
    "f_cash_runway": scat(np.where(OCF < 0, np.clip(sd(CASH, -OCF), 0, 20), 20.0)),
})

# shares outstanding forward-filled -> share turnover and a full market-cap grid
SH = np.full((n, S), np.nan)
SH[ta, ga] = pd.to_numeric(fp[sh], errors="coerce").to_numpy()
SHf = pd.DataFrame(SH, index=idx).ffill(limit=300).to_numpy()
F["turnover_63"] = np.log1p(sd(rm(V, 63), SHf))
MCAP = R * SHf


# peer-relative and multi-horizon features
# tradable universe for the development book: liquid $1-50 names
uni = np.isfinite(C) & (R >= 1.0) & (R < 50.0) & (dvol >= 5e5)


def peer_reb(M):
    """Demean a signal within size octiles at each rebalance (peer-relative)."""
    out_grid = np.full((n, S), np.nan)
    for t in rebs:
        s = np.where(uni[t] & np.isfinite(M[t]) & np.isfinite(MCAP[t]))[0]
        if len(s) < 80:
            continue
        octile = np.clip(np.argsort(np.argsort(MCAP[t, s])) * 8 // len(s), 0, 7)
        vals = M[t, s].copy()
        for b in range(8):
            in_bucket = octile == b
            if in_bucket.sum() > 3:
                vals[in_bucket] = M[t, s][in_bucket] - np.median(M[t, s][in_bucket])
        out_grid[t, s] = vals
    return out_grid


F["rv_vs_peers"] = -peer_reb(rv63)
F["ROA_vs_peers"] = peer_reb(F["f_ROA"])

# multi-horizon volatility, momentum and trend
slope126, r2_126 = s2.slope_r2(np.log(np.clip(C, 1e-6, None)), 126)
for w in (21, 42):
    F[f"rv_{w}"] = rstd(dlog, w)
F["dvn_63"] = np.sqrt(rm(np.where(dlog < 0, dlog * dlog, 0.0), 63))   # downside volatility
F["rv21_63"] = sd(rstd(dlog, 21), rstd(dlog, 63))                     # short vs medium vol ratio
F["rv63_126"] = sd(rstd(dlog, 63), rstd(dlog, 126))
F["volofvol"] = rstd(rstd(dlog, 21), 63)
F["slope126"] = slope126
F["r2_126"] = r2_126
for w in (21, 42, 63, 252):
    F[f"ret_{w}"] = sd(C, fl.shift(C, w)) - 1
for w in (21, 63, 126):
    F[f"dist_{w}h"] = sd(C, rext(C, w, "max")) - 1

NAMES = list(F)

# LightGBM config: deliberately shallow and regularized to resist overfitting
P = dict(num_leaves=7, max_depth=3, min_child_samples=300, learning_rate=0.03,
         feature_fraction=0.7, lambda_l2=10.0, verbose=-1, objective="regression")


# development backtest (only runs when executed as a script)
def build_training_set():
    """Stack the feature matrix X and per-name rank targets over 2012-2023."""
    groups, rawf, yrg = [], [], []
    for i, t in enumerate(rebs):
        if not (2012 <= int(YR[i]) <= 2023):
            continue
        s = np.where(uni[t])[0]
        if len(s) < 60:
            continue
        groups.append((t, s))
        rawf.append(H.fwd21(t)[s])
        yrg.append(int(YR[i]))

    feature_rows, grp_parts, yr_parts = [], [], []
    for gi, (t, s) in enumerate(groups):
        cols = [F[k][t, s] for k in NAMES]
        feature_rows.append(np.column_stack(cols))
        grp_parts.append(np.full(len(s), gi))
        yr_parts.append(np.full(len(s), yrg[gi]))
    X = np.vstack(feature_rows)
    grp = np.concatenate(grp_parts)
    yr = np.concatenate(yr_parts)

    # target = within-rebalance rank of the forward 21-day return, scaled to (0, 1]
    yrk = np.full(len(yr), np.nan)
    for gi in range(len(groups)):
        m = grp == gi
        y = rawf[gi] - np.nanmean(rawf[gi])
        order = np.argsort(np.argsort(np.nan_to_num(y, nan=-9)))
        yrk[m] = (order + 1) / m.sum()
    return groups, rawf, yrg, X, grp, yr, yrk


def washout_mask():
    """Recent high-volume breakdowns below the 20-day low (excluded from the book)."""
    mv = pd.DataFrame(V, index=idx).rolling(63, min_periods=30).median().to_numpy()
    p20low = rext(fl.shift(C, 1), 20, "min")
    wd = np.where(np.isfinite(ret) & np.isfinite(p20low),
                  (ret <= -0.08) & (V >= 3 * mv) & (C < p20low), False)
    return pd.DataFrame(wd.astype(float), index=idx).rolling(10, min_periods=1).max().to_numpy() > 0


def rank_ic(sc, rawf, yrg):
    """Mean rank-IC of the scores vs realized forward returns, 2016 onward."""
    ics = []
    for gi in range(len(sc)):
        if yrg[gi] < 2016:
            continue
        yv = rawf[gi] - np.nanmean(rawf[gi])
        ok = np.isfinite(sc[gi]) & np.isfinite(yv)
        if ok.sum() < 40:
            continue
        a = np.argsort(np.argsort(sc[gi][ok])).astype(float)
        b = np.argsort(np.argsort(yv[ok])).astype(float)
        a -= a.mean()
        b -= b.mean()
        denom = np.sqrt((a * a).sum() * (b * b).sum())
        if denom > 0:
            ics.append((a @ b) / denom)
    return float(np.mean(ics))


if __name__ == "__main__":
    groups, rawf, yrg, X, grp, yr, yrk = build_training_set()
    washex = washout_mask()

    # walk forward: each development year is predicted using only earlier years
    pred = np.full(len(yr), np.nan)
    imp = np.zeros(len(NAMES))
    for Y in H.DEV_YEARS:
        tr = yr < Y
        te = yr == Y
        if tr.sum() < 2000 or te.sum() == 0:
            continue
        mdl = lgb.train(P, lgb.Dataset(X[tr], yrk[tr]), num_boost_round=300)
        pred[te] = mdl.predict(X[te])
        imp += mdl.feature_importance("gain")
    sc = [pred[grp == gi] for gi in range(len(groups))]

    ic = rank_ic(sc, rawf, yrg)
    book_plain = H.book(sc, groups, rawf, yrg, topn=30, weighting="invvol",
                        perside="real", years=H.DEV_YEARS)
    book_washex = H.book(sc, groups, rawf, yrg, topn=30, weighting="invvol",
                         perside="real", years=H.DEV_YEARS, exclude=washex)

    print(f"development backtest - {len(NAMES)} features, 2016-2023 | IC {ic:+.4f}")
    print(f"  {'book':24s} {'net_total':>10s} {'net_ann':>8s} {'Sharpe':>7s} {'maxDD':>7s} {'cap$':>7s}")
    print(f"  {'top30 invvol':24s} {book_plain['total']:+10.1%} {book_plain['ann']:+8.1%} "
          f"{book_plain['sharpe']:7.2f} {book_plain['maxDD']:+7.0%} {book_plain['cap']/1e6:5.1f}M")
    print(f"  {'+ washout-exclusion':24s} {book_washex['total']:+10.1%} {book_washex['ann']:+8.1%} "
          f"{book_washex['sharpe']:7.2f} {book_washex['maxDD']:+7.0%} {book_washex['cap']/1e6:5.1f}M")
    print("year-by-year net (washout-excl): " +
          "  ".join(f"{y}:{book_washex['by'].get(y, 0):+.0%}" for y in H.DEV_YEARS))
    print("top 12 features by gain:", ", ".join(np.array(NAMES)[np.argsort(-imp)[:12]]))
