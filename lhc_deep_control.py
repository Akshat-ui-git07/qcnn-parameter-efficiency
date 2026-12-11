import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
LOG = open("lhc_deep_log.txt", "a")
def say(s):
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()

df = pd.read_csv('data_pp_ee-.csv')
X = df[['px1', 'py1']].values
y = df[['ptl1']].values

QCNN = np.array([0.9554, 0.9730, 0.9668, 0.9727, 0.9843])
M37  = np.array([0.9450, 0.9421, 0.9247, 0.9269, 0.9310])
ARCHS = [(4, 4), (5, 3), (3, 3, 3)]
LRS = [0.003, 0.01, 0.03, 0.1]

best_test = []
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for fold, (tv, te) in enumerate(kf.split(X)):
    X_a, X_v, y_a, y_v = train_test_split(X[tv], y[tv], test_size=0.2, random_state=1)
    sx = MinMaxScaler(feature_range=(0, np.pi)).fit(X_a)
    sy = MinMaxScaler(feature_range=(-1, 1)).fit(y_a)
    Xa, Xv, Xt = sx.transform(X_a), sx.transform(X_v), sx.transform(X[te])
    ya = sy.transform(y_a).ravel()
    y_te = y[te]
    best = None
    say(f"=== FOLD {fold} ===")
    for arch in ARCHS:
        for act in ["relu", "tanh"]:
            for lr in LRS:
                t0 = time.time()
                vs, ts = [], []
                for seed in range(5):
                    m = MLPRegressor(hidden_layer_sizes=arch, activation=act,
                                     learning_rate_init=lr, max_iter=2000, random_state=seed)
                    m.fit(Xa, ya)
                    vs.append(r2_score(y_v, sy.inverse_transform(m.predict(Xv).reshape(-1, 1))))
                    ts.append(r2_score(y_te, sy.inverse_transform(m.predict(Xt).reshape(-1, 1))))
                n = sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_)
                assert n == 37, f"expected 37 params, got {n} for arch {arch}"
                say(f"  {arch} {act} lr={lr}: val={np.mean(vs):.4f} test={np.mean(ts):.4f} ({time.time()-t0:.0f}s)")
                if best is None or np.mean(vs) > best[0]:
                    best = (np.mean(vs), np.mean(ts), arch, act, lr)
    say(f">> fold {fold}: chose {best[2]} {best[3]} lr={best[4]} val={best[0]:.4f} test={best[1]:.4f}")
    best_test.append(best[1])

b = np.array(best_test)
say("\nFINAL (deep 37-param MLPs, best by validation per fold)")
say(f"  deep MLP-37: {b.mean():.4f} +/- {b.std():.4f}  (1-hidden-layer MLP-37: {M37.mean():.4f})")
gap = QCNN - b
say(f"  QCNN - deep MLP-37: mean gap {gap.mean():+.4f} | QCNN higher in {(gap > 0).sum()}/5 folds")
say("  rule: gap < 0.03 -> architecture-shape effect; gap >= 0.03 and >=4/5 folds -> advantage survives")