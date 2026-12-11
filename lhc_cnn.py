"""
LHC size-matched CNN control (5-fold CV).
Same data, folds, inner split, scaling and tuning grid as lhc_cv.py.
Architecture (37 params): Conv1d(1->6, kernel 2, padding 1) -> act -> Linear(18->1)
Decision rule (fixed BEFORE running):
  |CNN - MLP-37| < 0.03 -> tie: the MLP was a fair classical stand-in
  CNN lower by >= 0.03  -> report: a small CNN is a weaker baseline
  CNN higher by >= 0.03 -> report: the QCNN's LHC edge shrinks
"""
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

QUICK = "--quick" in sys.argv
EPOCHS = 20 if QUICK else 300
SEEDS = [0] if QUICK else [0, 1, 2, 3, 4]
LRS = [0.01, 0.03, 0.1]
ACTS = ["relu", "tanh"]
BATCH = 200

LOG = open("lhc_cnn_log.txt", "a")
def say(s):
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()

df = pd.read_csv("data_pp_ee-.csv")
X = df[["px1", "py1"]].values
y = df[["ptl1"]].values
say(f"LHC: X {X.shape}, y {y.shape}  {'(QUICK TEST)' if QUICK else ''}")


class TinyCNN(torch.nn.Module):
    def __init__(self, act, channels=6):
        super().__init__()
        self.conv = torch.nn.Conv1d(1, channels, kernel_size=2, padding=1)
        self.act = torch.nn.ReLU() if act == "relu" else torch.nn.Tanh()
        self.out = torch.nn.Linear(channels * 3, 1)

    def forward(self, x):
        h = self.act(self.conv(x.unsqueeze(1)))
        return self.out(h.flatten(1)).squeeze(1)


N_PARAMS = sum(p.numel() for p in TinyCNN("relu").parameters())
assert N_PARAMS == 37, N_PARAMS
say(f"CNN parameters: {N_PARAMS}")


def prepare(X_tv, y_tv, X_te, y_te):
    X_a, X_v, y_a, y_v = train_test_split(X_tv, y_tv, test_size=0.2, random_state=1)
    sx = MinMaxScaler(feature_range=(0, np.pi)).fit(X_a)
    sy = MinMaxScaler(feature_range=(-1, 1)).fit(y_a)
    return dict(X_a=sx.transform(X_a), X_v=sx.transform(X_v), X_t=sx.transform(X_te),
                y_a=sy.transform(y_a).ravel(), y_v=y_v, y_t=y_te, sy=sy)


def train_cnn(D, act, lr, seed):
    torch.manual_seed(seed)
    model = TinyCNN(act)
    Xa, ya = torch.tensor(D["X_a"]), torch.tensor(D["y_a"])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(Xa))
        total, n = 0.0, 0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = torch.mean((model(Xa[idx]) - ya[idx]) ** 2)
            loss.backward()
            opt.step()
            total += loss.item(); n += 1
        sched.step(total / n)

    def r2(Xs, y_true):
        with torch.no_grad():
            p = model(torch.tensor(Xs)).numpy().reshape(-1, 1)
        return r2_score(y_true, D["sy"].inverse_transform(p))
    return r2(D["X_v"], D["y_v"]), r2(D["X_t"], D["y_t"])


kf = KFold(n_splits=5, shuffle=True, random_state=42)
results = []
t_start = time.time()
for fold, (tv_idx, te_idx) in enumerate(kf.split(X)):
    if QUICK and fold > 0:
        break
    say(f"=== FOLD {fold} ===")
    D = prepare(X[tv_idx], y[tv_idx], X[te_idx], y[te_idx])
    best = None
    for act in ACTS:
        for lr in LRS:
            vs, ts = [], []
            for seed in SEEDS:
                v, t = train_cnn(D, act, lr, seed)
                vs.append(v); ts.append(t)
            say(f"  CNN-37 [{act} lr={lr}]: val={np.mean(vs):.4f} test={np.mean(ts):.4f}")
            if best is None or np.mean(vs) > best[0]:
                best = (np.mean(vs), np.mean(ts), act, lr)
    results.append(best[1])
    say(f"  >> fold {fold}: chose {best[2]} lr={best[3]} (val={best[0]:.4f}) test={best[1]:.4f}")

c = np.array(results)
say("\nFINAL (LHC 5-fold CV, CNN-37)")
say(f"  CNN-37 : {c.mean():.4f} +/- {c.std():.4f}   per fold: {np.round(c, 4).tolist()}")
say("  Reference from lhc_cv.py:  QCNN-36 0.9704 +/- 0.0094 | MLP-37 0.9339 +/- 0.0082")
gap = c.mean() - 0.9339
if abs(gap) < 0.03:
    verdict = "CNN-37 and MLP-37 TIE (gap < 0.03): the MLP was a fair classical stand-in."
elif gap < 0:
    verdict = "CNN-37 is LOWER than MLP-37 by >= 0.03: report it; QCNN edge over a small CNN is larger."
else:
    verdict = "CNN-37 is HIGHER than MLP-37 by >= 0.03: report it; QCNN edge on LHC shrinks."
say(f"  gap (CNN - MLP-37) = {gap:+.4f}  ->  {verdict}")
say(f"  total time: {time.time() - t_start:.0f}s")