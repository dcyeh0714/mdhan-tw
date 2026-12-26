"""資料抓取、特徵、標籤、Hypergraph、回測、紙上交易（不需要 torch）"""
import datetime
import time

import numpy as np
import pandas as pd
import requests
from numpy.lib.stride_tricks import sliding_window_view

from config import *


# ======================== 股票清單 ========================
def _pick(df, cands):
    for c in cands:
        if c in df.columns:
            return df[c]
    raise KeyError(f"找不到欄位 {cands}")


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def get_universe(n=UNIVERSE_SIZE):
    """證交所 / 櫃買 OpenAPI → {ticker: 名稱}，依當日成交金額取前 n 名普通股。失敗回傳 None。"""
    rows = []
    try:
        d = pd.DataFrame(requests.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", timeout=30).json())
        rows.append(pd.DataFrame({"code": _pick(d, ["Code"]).astype(str), "name": _pick(d, ["Name"]),
                                  "value": _num(_pick(d, ["TradeValue"])), "sfx": ".TW"}))
    except Exception as e:
        print("⚠️ 上市清單失敗：", e)
    try:
        d = pd.DataFrame(requests.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes", timeout=30).json())
        rows.append(pd.DataFrame({"code": _pick(d, ["SecuritiesCompanyCode", "Code"]).astype(str),
                                  "name": _pick(d, ["CompanyName", "Name"]),
                                  "value": _num(_pick(d, ["TransactionAmount", "TradeValue", "TradingAmount"])),
                                  "sfx": ".TWO"}))
    except Exception as e:
        print("⚠️ 上櫃清單失敗：", e)
    if not rows:
        return None
    u = pd.concat(rows)
    u = u[u["code"].str.fullmatch(r"[1-9]\d{3}")].dropna(subset=["value"])
    u = u.sort_values("value", ascending=False).drop_duplicates("code").head(n)
    print(f"股票池：上市 {(u.sfx == '.TW').sum()} 檔、上櫃 {(u.sfx == '.TWO').sum()} 檔")
    return dict(zip(u["code"] + u["sfx"], u["name"]))


# ======================== 下載 ========================
def clean(df):
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = pd.DatetimeIndex(df.index).normalize()
    df = df[~df.index.duplicated(keep="last")]
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna(how="all")


def fetch(ticker, years=YEARS):
    import yfinance as yf
    end = datetime.date.today() + datetime.timedelta(days=1)
    start = end - datetime.timedelta(days=int(365.25 * years))
    for _ in range(3):
        try:
            df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
            return None if df.empty else clean(df)
        except Exception:
            time.sleep(2)
    return None


def load_all(tickers):
    """'2330' 會先試 .TW 再試 .TWO；'2330.TW' 直接用"""
    out = {}
    for i, code in enumerate(tickers):
        for tk in ([code] if "." in code else [code + ".TW", code + ".TWO"]):
            df = fetch(tk)
            if df is not None and len(df):
                out[tk] = df
                break
        if (i + 1) % 25 == 0:
            print(f"  已下載 {i + 1}/{len(tickers)}")
        time.sleep(0.05)
    return out


# ======================== 對齊 / 特徵 / 標籤 ========================
def align(frames, market_df, min_coverage=MIN_COVERAGE):
    # Yahoo 的 ^TWII 常比個股晚一天更新；以大盤日期為主，再補上「多數個股都有資料」的日期
    cnt = pd.concat([df["Close"].notna().rename(k) for k, df in frames.items()], axis=1).sum(axis=1)
    extra = cnt.index[(cnt >= 0.8 * len(frames)) & (cnt.index > market_df.index.max())]
    dates = market_df.index.union(extra)
    market_df = market_df.reindex(dates).ffill()
    keep = {}
    for tk, df in frames.items():
        df = df.reindex(dates)
        if df["Close"].notna().mean() < min_coverage:
            continue
        px = ["Open", "High", "Low", "Close"]
        df[px] = df[px].ffill().bfill()
        df["Volume"] = df["Volume"].fillna(0)
        keep[tk] = df
    codes = sorted(keep)
    P = np.stack([keep[c][FEATS].values for c in codes]).astype(np.float32)
    M = market_df[FEATS].ffill().bfill().fillna(0).values.astype(np.float32)
    return codes, dates, P, M


def normalize_window(W):
    """只用視窗內資料：價格相對最後一天收盤 ×20；成交量 log 後視窗內 z-score"""
    last_close = W[..., -1:, 1:2]
    price = (W[..., :4] / (last_close + 1e-9) - 1.0) * 20.0
    logv = np.log1p(np.maximum(W[..., 4:5], 0))
    vol = (logv - logv.mean(axis=-2, keepdims=True)) / (logv.std(axis=-2, keepdims=True) + 1e-6)
    return np.concatenate([price, vol], axis=-1).astype(np.float32)


def make_samples(P, M):
    Xw = sliding_window_view(P, T, axis=1).transpose(0, 1, 3, 2)
    Mw = sliding_window_view(M, T, axis=0).transpose(0, 2, 1)
    X = normalize_window(Xw).transpose(1, 0, 2, 3)     # K x N x T x 5
    Mx = normalize_window(Mw)                          # K x T x 5
    return X, Mx, np.arange(T - 1, P.shape[1])


def build_Y(P, end_idx, hold=HOLD_DAYS):
    """訊號在第 t 天收盤後 → t+1 開盤買 → t+1+hold 開盤賣"""
    N, days, _ = P.shape
    O = P[:, :, 0]
    Y = np.full((len(end_idx), N), np.nan, dtype=np.float32)
    tradable = np.zeros((len(end_idx), N), dtype=bool)
    for k, t in enumerate(end_idx):
        if t + 1 + hold < days:
            Y[k] = O[:, t + 1 + hold] / (O[:, t + 1] + 1e-9) - 1.0
            tradable[k] = P[:, t + 1, 4] > 0
    return Y, tradable


def split_indices(Y, val_days=VAL_DAYS, test_days=TEST_DAYS, hold=HOLD_DAYS):
    labeled = np.where(~np.isnan(Y).all(axis=1))[0]
    n, gap = len(labeled), hold + 1
    test = labeled[n - test_days:]
    val = labeled[n - test_days - gap - val_days: n - test_days - gap]
    train = labeled[:n - test_days - 2 * gap - val_days]
    if len(train) < 200:
        raise ValueError(f"訓練樣本只有 {len(train)} 個")
    return train, val, test


def build_hypergraph(X_win, M_win, thresh=HG_THRESH):
    N, Tloc, Dp = X_win.shape
    hi, lo = thresh
    x = X_win - X_win.mean(axis=1, keepdims=True)
    m = M_win - M_win.mean(axis=0, keepdims=True)
    den = np.sqrt((x ** 2).sum(1) * (m ** 2).sum(0)[None, :])
    r = np.where(den > 1e-9, (x * m[None]).sum(1) / np.maximum(den, 1e-12), 0.0)
    idx = np.select([r >= hi, r >= lo, r <= -hi, r <= -lo], [0, 1, 3, 2], default=-1)
    H = np.zeros((N, 4 * Dp), dtype=np.float32)
    n_i, a_i = np.nonzero(idx >= 0)
    H[n_i, a_i * 4 + idx[n_i, a_i]] = 1.0
    W = np.tile(np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32), Dp) * (H.sum(0) > 0)
    return H, W.astype(np.float32)


# ======================== 回測 ========================
def round_trip_cost():
    return 2 * FEE_RATE * FEE_DISCOUNT + TAX_RATE


def pick_top(scores, tradable, k=TOP_K):
    s = np.where(tradable, scores, -np.inf)
    return [int(i) for i in np.argsort(-s)[:k] if np.isfinite(s[i])]


def backtest(scores, Y, tradable, ks, end_idx, dates, bench_open, hold=HOLD_DAYS):
    rows, cost = [], round_trip_cost()
    for j in range(0, len(ks), hold):
        k, t = ks[j], end_idx[ks[j]]
        picks = pick_top(scores[j], tradable[k])
        if not picks:
            continue
        y = Y[k]
        rows.append({"entry_date": dates[t + 1], "exit_date": dates[t + 1 + hold],
                     "model_gross": float(np.mean(y[picks])),
                     "model_net": float(np.mean(y[picks]) - cost),
                     "equal_weight": float(np.nanmean(y[tradable[k]])),
                     "benchmark": float(bench_open[t + 1 + hold] / bench_open[t + 1] - 1)})
    return pd.DataFrame(rows)


def daily_ic(scores, Y):
    from scipy.stats import spearmanr
    out = []
    for s, y in zip(scores, Y):
        ok = ~np.isnan(y)
        if ok.sum() > 5:
            r = spearmanr(s[ok], y[ok])[0]
            if not np.isnan(r):
                out.append(r)
    return np.array(out)


def perf(r, hold=HOLD_DAYS):
    r = np.asarray(r, dtype=float)
    if len(r) == 0:
        return {}
    eq = np.cumprod(1 + r)
    per_year = 252 / hold
    yrs = len(r) / per_year
    return {"總報酬": f"{eq[-1] - 1:+.1%}",
            "年化報酬": f"{eq[-1] ** (1 / yrs) - 1:+.1%}" if len(r) >= per_year / 4 else "（期數太少）",
            "夏普值": f"{r.mean() / (r.std() + 1e-12) * np.sqrt(per_year):.2f}" if len(r) > 2 else "-",
            "最大回撤": f"{(eq / np.maximum.accumulate(eq) - 1).min():.1%}",
            "每期賺錢比例": f"{(r > 0).mean():.0%}",
            "期數": str(len(r))}


def perf_table(df):
    return pd.DataFrame({"模型（扣成本）": perf(df["model_net"]),
                         "模型（未扣成本）": perf(df["model_gross"]),
                         "等權重（≈亂選）": perf(df["equal_weight"]),
                         f"{BENCHMARK} 持有": perf(df["benchmark"])})


def plot_curves(df, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for col, lab, ls in [("model_net", "Model (after costs)", "-"), ("model_gross", "Model (before costs)", "--"),
                         ("equal_weight", "Equal-weight universe", "-"), ("benchmark", BENCHMARK, "-")]:
        ax.plot(pd.to_datetime(df["exit_date"]), np.cumprod(1 + df[col].astype(float)) - 1, label=lab, ls=ls)
    ax.axhline(0, color="gray", lw=0.8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ======================== 紙上交易 ========================
PICK_COLS = ["signal_date", "tickers", "names", "scores", "active"]
PERF_COLS = ["signal_date", "entry_date", "exit_date", "tickers",
             "model_gross", "model_net", "equal_weight", "benchmark"]


def log_pick(picks_df, signal_date, tickers, names, scores, dates, hold=HOLD_DAYS):
    """記錄今天的選股。若上一筆「實際持有」還沒滿 hold 天，這筆只記錄（active=False），不算進績效。"""
    sd = pd.Timestamp(signal_date).strftime("%Y-%m-%d")
    if (picks_df["signal_date"] == sd).any():
        return picks_df, False                      # 假日或重複執行：已記錄過
    active = True
    act = picks_df[picks_df["active"].astype(str) == "True"]
    if len(act):
        last = pd.Timestamp(act["signal_date"].iloc[-1])
        pos = {d: i for i, d in enumerate(dates)}
        if last in pos and pos[pd.Timestamp(sd)] - pos[last] < hold:
            active = False
    row = {"signal_date": sd, "tickers": ";".join(tickers), "names": ";".join(names),
           "scores": ";".join(f"{s:.3f}" for s in scores), "active": str(active)}
    return pd.concat([picks_df, pd.DataFrame([row])], ignore_index=True), active


def realize_paper(picks_df, perf_df, frames, dates, codes, P, bench_open, hold=HOLD_DAYS):
    """把持有期已結束的 active 選股算出實際報酬，追加到 perf_df（已算過的不重算）"""
    done = set(perf_df["signal_date"])
    pos = {d: i for i, d in enumerate(dates)}
    cidx = {c: i for i, c in enumerate(codes)}
    cost = round_trip_cost()
    new = []
    for r in picks_df[picks_df["active"].astype(str) == "True"].itertuples():
        if r.signal_date in done:
            continue
        t = pos.get(pd.Timestamp(r.signal_date))
        if t is None or t + 1 + hold >= len(dates):
            continue                                # 還在持有中
        d_in, d_out = dates[t + 1], dates[t + 1 + hold]
        rets = []
        for tk in r.tickers.split(";"):
            if tk in cidx:
                o = P[cidx[tk], :, 0]
                rets.append(o[t + 1 + hold] / o[t + 1] - 1)
            elif tk in frames and d_in in frames[tk].index and d_out in frames[tk].index:
                rets.append(frames[tk].loc[d_out, "Open"] / frames[tk].loc[d_in, "Open"] - 1)
        if not rets:
            continue
        g = float(np.mean(rets))
        o = P[:, :, 0]
        ew = float(np.nanmean(o[:, t + 1 + hold] / o[:, t + 1] - 1))
        new.append({"signal_date": r.signal_date, "entry_date": d_in.strftime("%Y-%m-%d"),
                    "exit_date": d_out.strftime("%Y-%m-%d"), "tickers": r.tickers,
                    "model_gross": g, "model_net": g - cost, "equal_weight": ew,
                    "benchmark": float(bench_open[t + 1 + hold] / bench_open[t + 1] - 1)})
    if new:
        perf_df = pd.concat([perf_df, pd.DataFrame(new)], ignore_index=True)
    return perf_df
