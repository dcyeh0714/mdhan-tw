"""MDHAN 模型與訓練（需要 torch）"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import *
from pipeline import build_hypergraph, daily_ic

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AttMGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.Wf = nn.Linear(2 * DP, DP)
        self.Wh = nn.Linear(2 * DP, DS)
        self.Wr = nn.Linear(2 * DS, DS)
        self.Wz = nn.Linear(2 * DS, DS)
        self.Wc = nn.Linear(2 * DS, DS)
        self.att_w = nn.Parameter(torch.randn(DS) * 0.1)
        self.att_b = nn.Parameter(torch.zeros(1))

    def forward(self, X, M):
        N, Tloc, _ = X.shape
        c_prev = X.new_zeros(N, DS)
        C = []
        for t in range(Tloc):
            x = X[:, t, :]
            m = M[t].unsqueeze(0).expand(N, -1)
            f = torch.sigmoid(self.Wf(torch.cat([x, m], 1)))
            fused = torch.tanh(self.Wh(torch.cat([f * m, x], 1)))
            r = torch.sigmoid(self.Wr(torch.cat([c_prev, fused], 1)))
            z = torch.sigmoid(self.Wz(torch.cat([c_prev, fused], 1)))
            c_tilde = torch.tanh(self.Wc(torch.cat([r * c_prev, fused], 1)))
            c_prev = (1 - z) * c_prev + z * c_tilde
            C.append(c_prev)
        C = torch.stack(C, 1)
        att = torch.softmax(torch.tanh(C @ self.att_w + self.att_b), 1)
        return (C * att.unsqueeze(-1)).sum(1)


class GAT(nn.Module):
    def __init__(self):
        super().__init__()
        self.W = nn.Linear(DS, DR)
        self.Ws = nn.Linear(DS, DR)     # 自己的資訊
        self.a = nn.Linear(2 * DS, 1)

    def forward(self, S):
        N = S.shape[0]
        pair = torch.cat([S.unsqueeze(1).expand(N, N, -1), S.unsqueeze(0).expand(N, N, -1)], -1)
        e = F.leaky_relu(self.a(pair).squeeze(-1))
        e = e.masked_fill(torch.eye(N, device=S.device, dtype=torch.bool), -1e9)
        neigh = torch.softmax(e, 1) @ self.W(S)
        # 舊版只回傳「其他股票的加權平均」，每檔股票拿到的幾乎一樣 → 分數全部相同。
        # 加上自己的特徵，個股差異才保留得下來。
        return self.Ws(S) + neigh


class HyperGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.Wa = nn.Linear(DR + DP, DR)
        self.P = nn.Linear(DR, DR)
        self.a = nn.Parameter(torch.randn(E, DR) * 0.1)

    def forward(self, U, M_t, H, W):
        x = torch.relu(self.Wa(torch.cat([U, M_t.unsqueeze(0).expand(U.shape[0], -1)], 1)))
        beta = torch.softmax(F.leaky_relu(x @ self.a.t()), 1)
        bm = beta * H
        hfeat = (bm.t() @ U) / (bm.sum(0).unsqueeze(1) + 1e-9)
        return self.P(beta @ (hfeat * W.unsqueeze(1))) + U


class MDHAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.mgru, self.gat, self.hg = AttMGRU(), GAT(), HyperGraph()
        self.pred = nn.Linear(DR, 1)

    def forward(self, X, M, H, W):
        U = self.gat(self.mgru(X, M))
        return self.pred(self.hg(U, M[-1], H, W)).squeeze(-1)


def mdhan_loss(score, y, alpha=ALPHA):
    mse = F.mse_loss(score, y)
    ds = score.unsqueeze(1) - score.unsqueeze(0)
    dy = y.unsqueeze(1) - y.unsqueeze(0)
    return mse + alpha * F.relu(-ds * dy).mean()


class SampleBank:
    def __init__(self, X, Mx, Y):
        self.X, self.Mx, self.Y, self.cache = X, Mx, Y, {}

    def get(self, k):
        if k not in self.cache:
            H, W = build_hypergraph(self.X[k], self.Mx[k])
            y = self.Y[k]
            if EXCESS_LABEL and not np.isnan(y).all():
                y = y - np.nanmean(y)
            y = np.nan_to_num(y, nan=0.0).astype(np.float32) * 100.0
            self.cache[k] = tuple(torch.tensor(a, device=device) for a in (self.X[k], self.Mx[k], H, W, y))
        return self.cache[k]


@torch.no_grad()
def predict_scores(model, bank, ks):
    model.eval()
    return np.stack([model(*bank.get(k)[:4]).cpu().numpy() for k in ks])


def train(bank, train_idx, val_idx=None, epochs=EPOCHS, verbose=True):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = MDHAN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    best, best_state, best_ep, bad = -np.inf, None, epochs, 0
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for k in np.random.permutation(train_idx):
            X, M, H, W, y = bank.get(k)
            loss = mdhan_loss(model(X, M, H, W), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item()
        msg = f"epoch {ep:2d} | loss {total / len(train_idx):.4f}"
        if val_idx is not None:
            ic = daily_ic(predict_scores(model, bank, val_idx), bank.Y[val_idx]).mean()
            msg += f" | 驗證 IC {ic:+.4f}"
            if ic > best:
                best, best_ep, bad = ic, ep, 0
                best_state = {n: v.detach().clone() for n, v in model.state_dict().items()}
            else:
                bad += 1
        if verbose:
            print(msg, flush=True)
        if val_idx is not None and bad >= PATIENCE:
            print(f"early stopping，採用第 {best_ep} 輪")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep, (best if val_idx is not None else None)


def save(model, path):
    torch.save(model.state_dict(), path)


def load(path):
    m = MDHAN().to(device)
    m.load_state_dict(torch.load(path, map_location=device))
    m.eval()
    return m


@torch.no_grad()
def score_window(model, Xw, Mw):
    H, W = build_hypergraph(Xw, Mw)
    model.eval()
    return model(*[torch.tensor(a, device=device) for a in (Xw, Mw, H, W)]).cpu().numpy()
