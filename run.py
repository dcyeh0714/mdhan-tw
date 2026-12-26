"""每日主程式：下載 → （每週）訓練 + 回測 → 選股 → 紙上交易績效 → 產生報告
用法：python run.py            # 一般執行
      python run.py --retrain  # 強制重新訓練
"""
import argparse
import datetime
import json
import os

import numpy as np
import pandas as pd

from config import *
import pipeline as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
D_MODEL, D_REP, D_PAPER = (os.path.join(ROOT, d) for d in ("models", "reports", "paper_trading"))
META, WEIGHTS = os.path.join(D_MODEL, "meta.json"), os.path.join(D_MODEL, "mdhan_v2.pt")  # 改版後檔名不同 → 自動重新訓練
PICKS, PERF = os.path.join(D_PAPER, "picks.csv"), os.path.join(D_PAPER, "performance.csv")


def read_csv(path, cols):
    if os.path.exists(path):
        return pd.read_csv(path, dtype=str).fillna("")
    return pd.DataFrame(columns=cols)


def main(force_retrain=False):
    for d in (D_MODEL, D_REP, D_PAPER):
        os.makedirs(d, exist_ok=True)
    today = datetime.date.today()
    meta = json.load(open(META, encoding="utf-8")) if os.path.exists(META) else None
    need_train = (force_retrain or meta is None or not os.path.exists(WEIGHTS)
                  or (today - datetime.date.fromisoformat(meta["trained_on"])).days >= RETRAIN_EVERY_DAYS)

    # ---------- 1. 股票池 ----------
    if need_train:
        names = pl.get_universe() or {}
        tickers = list(names) if names else FALLBACK_TICKERS
    else:
        names, tickers = meta["names"], meta["tickers"]
    picks_df = read_csv(PICKS, pl.PICK_COLS)
    perf_df = read_csv(PERF, pl.PERF_COLS)
    for c in ["model_gross", "model_net", "equal_weight", "benchmark"]:
        perf_df[c] = pd.to_numeric(perf_df[c])
    # 還在持有中的舊選股也要下載，才能算報酬
    pending = picks_df[(picks_df["active"] == "True") & (~picks_df["signal_date"].isin(perf_df["signal_date"]))]
    extra = sorted({t for s in pending["tickers"] for t in s.split(";") if t} - set(tickers))

    # ---------- 2. 下載 ----------
    print("=== 下載資料 ===", flush=True)
    frames = pl.load_all(tickers + extra)
    market, bench = pl.fetch(MARKET), pl.fetch(BENCHMARK)
    model_frames = {k: v for k, v in frames.items() if k not in extra}
    codes, dates, P, M = pl.align(model_frames, market)
    bench_open = bench["Open"].reindex(dates).ffill().bfill().values
    print(f"{len(codes)} 檔、{len(dates)} 天，最新 {dates[-1].date()}")
    X, Mx, end_idx = pl.make_samples(P, M)
    Y, tradable = pl.build_Y(P, end_idx)

    import model as md

    # ---------- 3. 訓練 + 測試期回測 ----------
    if need_train:
        print("=== 訓練 ===", flush=True)
        tr, va, te = pl.split_indices(Y)
        bank = md.SampleBank(X, Mx, Y)
        mdl, best_ep, val_ic = md.train(bank, tr, va)
        scores = md.predict_scores(mdl, bank, te)
        ic = pl.daily_ic(scores, Y[te])
        ic_t = ic.mean() / (ic.std() + 1e-12) * np.sqrt(len(ic))
        bt = pl.backtest(scores, Y, tradable, te, end_idx, dates, bench_open)
        pl.plot_curves(bt, os.path.join(D_REP, "backtest.png"),
                       f"Backtest on held-out test period (hold {HOLD_DAYS}d, top {TOP_K})")
        with open(os.path.join(D_REP, "backtest.md"), "w", encoding="utf-8") as f:
            f.write(f"# 測試期回測（{today} 訓練）\n\n")
            f.write(f"測試期：{dates[end_idx[te[0]]].date()} ~ {dates[end_idx[te[-1]]].date()}（模型沒看過）\n\n")
            f.write(f"- 驗證 IC：{val_ic:+.4f}（第 {best_ep} 輪）\n")
            f.write(f"- 測試 IC：{ic.mean():+.4f}，t 值 {ic_t:.2f}（|t|<2 ≈ 和亂猜沒有顯著差別）\n\n")
            f.write(pl.perf_table(bt).to_markdown() + "\n\n![](backtest.png)\n")
        print("=== 用全部資料重訓 ===", flush=True)
        all_idx = np.where(~np.isnan(Y).all(axis=1))[0]
        mdl, _, _ = md.train(bank, all_idx, None, epochs=best_ep, verbose=False)
        md.save(mdl, WEIGHTS)
        meta = {"trained_on": today.isoformat(), "best_epoch": best_ep, "val_ic": float(val_ic),
                "test_ic": float(ic.mean()), "test_ic_t": float(ic_t),
                "tickers": codes, "names": {c: names.get(c, "") for c in codes}}
        json.dump(meta, open(META, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    else:
        mdl = md.load(WEIGHTS)

    # ---------- 4. 今日選股 ----------
    s = md.score_window(mdl, X[-1], Mx[-1])
    idx = pl.pick_top(s, P[:, -1, 4] > 0)
    pick_codes = [codes[i] for i in idx]
    pick_names = [meta["names"].get(c, "") for c in pick_codes]
    picks_df, active = pl.log_pick(picks_df, dates[-1], pick_codes, pick_names, s[idx], dates)
    picks_df.to_csv(PICKS, index=False, encoding="utf-8-sig")
    # 分數的「大小」不重要，重要的是排名；只有很多股票分數完全相同時才代表模型沒有區分能力
    flat = np.unique(np.round(s, 7)).size < len(s) * 0.5 or float(np.std(s)) < 1e-9
    z = (s - s.mean()) / (s.std() + 1e-12)
    rank = pd.DataFrame({"代號": codes, "名稱": [meta["names"].get(c, "") for c in codes],
                         "相對分數(z)": z.round(2), "最新收盤": P[:, -1, 1].round(2)}).sort_values("相對分數(z)", ascending=False)
    rank.to_csv(os.path.join(D_REP, "latest_ranking.csv"), index=False, encoding="utf-8-sig")

    # ---------- 5. 紙上交易績效 ----------
    perf_df = pl.realize_paper(picks_df, perf_df, frames, dates, codes, P, bench_open)
    perf_df.to_csv(PERF, index=False, encoding="utf-8-sig")
    if len(perf_df):
        pl.plot_curves(perf_df, os.path.join(D_REP, "paper_trading.png"), "Paper trading (live, since start)")

    # ---------- 6. 報告 ----------
    stale = dates[-1].date() < today and today.weekday() < 5
    with open(os.path.join(D_REP, "latest.md"), "w", encoding="utf-8") as f:
        f.write(f"# MDHAN 每日報告 — {today}\n\n資料最新日期：{dates[-1].date()}"
                f"{'（⚠️ 今天的資料還沒更新，可能是假日或 Yahoo 延遲）' if stale else ''}\n\n")
        f.write(f"## 今日選股 Top-{TOP_K}\n\n")
        f.write(("**本期換股**：下一個交易日開盤買進，持有 " + str(HOLD_DAYS) + " 個交易日後賣出\n\n") if active
                else "（上一期還在持有中，這份只記錄，不換股）\n\n")
        if flat:
            f.write("⚠️ **所有股票分數幾乎相同（模型沒有區分能力），這期選股沒有參考價值。**\n\n")
        f.write(rank.head(TOP_K).to_markdown(index=False) + "\n\n")
        f.write("## 紙上交易績效（從開始自動執行後的真實表現）\n\n")
        if len(perf_df):
            f.write(pl.perf_table(perf_df).to_markdown() + "\n\n![](paper_trading.png)\n\n")
        else:
            f.write(f"還沒有完成的持有期（第一筆約 {HOLD_DAYS + 1} 個交易日後出現）\n\n")
        f.write(f"## 模型狀態\n\n- 上次訓練：{meta['trained_on']}（每 {RETRAIN_EVERY_DAYS} 天重訓）\n"
                f"- 測試 IC：{meta['test_ic']:+.4f}（t = {meta['test_ic_t']:.2f}）→ 詳見 [backtest.md](backtest.md)\n")
    print(open(os.path.join(D_REP, "latest.md"), encoding="utf-8").read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true")
    main(ap.parse_args().retrain)
