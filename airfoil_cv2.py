import time
import warnings
import torch
import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
dev = qml.device("default.qubit", wires=4)

LOG = open("airfoil_cv2_log.txt", "a")
def say(s):
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()

df = pd.read_csv('airfoil_self_noise.dat', sep='\t', header=None)
X = df.iloc[:, 0:5].values
y = df.iloc[:, 5].values.reshape(-1, 1)
assert X.shape == (1503, 5) and y.shape == (1503, 1)

def encode(x):
    qml.RY(x[:, 0], wires=0)
    qml.RY(x[:, 1], wires=1)
    qml.RY(x[:, 2], wires=2)
    qml.RY(x[:, 3], wires=3)
    qml.RX(x[:, 4], wires=0)

def conv(w, o):
    qml.CNOT(wires=[0, 1]); qml.RY(w[o], wires=0);   qml.RY(w[o+1], wires=1)
    qml.CNOT(wires=[1, 2]); qml.RY(w[o+2], wires=1); qml.RY(w[o+3], wires=2)
    qml.CNOT(wires=[2, 3]); qml.RY(w[o+4], wires=2); qml.RY(w[o+5], wires=3)

def make_circuit(n_blocks):
    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, w):
        encode(x)
        for k in range(n_blocks):
            if k > 0 and k % 2 == 0:
                encode(x)
            conv(w, 6 * k)
        b = 6 * n_blocks
        qml.CNOT(wires=[1, 0]); qml.CNOT(wires=[3, 2])
        for i in range(4):
            qml.RY(w[b + i], wires=i)
        qml.CNOT(wires=[0, 1]); qml.CNOT(wires=[2, 3])
        for i in range(4):
            qml.RY(w[b + 4 + i], wires=i)
        qml.CNOT(wires=[1, 2])
        for i in range(4):
            qml.RY(w[b + 8 + i], wires=i)
        return qml.expval(qml.PauliZ(0))
    return circuit

MLP_H = [5, 8, 12]            # about 36, 57, 85 params
QCNN_BLOCKS = [4, 8, 12]      # 36, 60, 84 params
LRS = [0.01, 0.03]
circuits = {nb: make_circuit(nb) for nb in QCNN_BLOCKS}

res_mlp = {h: [] for h in MLP_H}
res_qcnn = {nb: [] for nb in QCNN_BLOCKS}
chosen_lr = {nb: [] for nb in QCNN_BLOCKS}
mlp_params, qcnn_params = {}, {}

kf = KFold(n_splits=5, shuffle=True, random_state=42)
for fold, (tv_idx, te_idx) in enumerate(kf.split(X)):
    say(f"=== FOLD {fold} ===")
    X_tv, y_tv = X[tv_idx], y[tv_idx]
    X_te, y_te = X[te_idx], y[te_idx]
    X_a, X_v, y_a, y_v = train_test_split(X_tv, y_tv, test_size=0.2, random_state=1)
    sx = MinMaxScaler(feature_range=(0, np.pi)).fit(X_a)
    sy = MinMaxScaler(feature_range=(-1, 1)).fit(y_a)
    Xa_s, Xv_s, Xt_s = sx.transform(X_a), sx.transform(X_v), sx.transform(X_te)
    ya_s = sy.transform(y_a).ravel()

    # ---- MLP (same as airfoil_cv.py) ----
    for h in MLP_H:
        best = None
        for act in ["relu", "tanh"]:
            for lr in [0.01, 0.03]:
                vs, ts = [], []
                for seed in range(5):
                    m = MLPRegressor(hidden_layer_sizes=(h,), activation=act,
                                     learning_rate_init=lr, max_iter=3000, random_state=seed)
                    m.fit(Xa_s, ya_s)
                    vs.append(r2_score(y_v, sy.inverse_transform(m.predict(Xv_s).reshape(-1, 1))))
                    ts.append(r2_score(y_te, sy.inverse_transform(m.predict(Xt_s).reshape(-1, 1))))
                if best is None or np.mean(vs) > best[0]:
                    best = (np.mean(vs), np.mean(ts), act, lr)
                mlp_params[h] = sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_)
        res_mlp[h].append(best[1])
        say(f"  MLP h={h} ({mlp_params[h]} params) [{best[2]} lr={best[3]}]: val={best[0]:.4f} test={best[1]:.4f}")

    # ---- QCNN: 2 learning rates x 3 seeds, best lr picked on validation ----
    Xa_t, Xv_t, Xt_t = torch.tensor(Xa_s), torch.tensor(Xv_s), torch.tensor(Xt_s)
    ya_t = torch.tensor(ya_s)

    def r2_on(circuit, Xt, y_true, w):
        with torch.no_grad():
            p = sy.inverse_transform(circuit(Xt, w).numpy().reshape(-1, 1))
        return r2_score(y_true, p)

    for nb in QCNN_BLOCKS:
        n_params = 6 * nb + 12
        qcnn_params[nb] = n_params
        circuit = circuits[nb]
        per_lr = {}
        for lr in LRS:
            vs, ts = [], []
            for seed in [fold, fold + 100, fold + 200]:   # seed=fold reproduces airfoil_cv.py at lr 0.01
                t0 = time.time()
                torch.manual_seed(seed)
                w = torch.nn.Parameter(torch.rand(n_params) * 2 * np.pi)
                opt = torch.optim.Adam([w], lr=lr)
                sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
                for epoch in range(150):
                    perm = torch.randperm(len(Xa_t))
                    total, n = 0.0, 0
                    for i in range(0, len(perm), 32):
                        idx = perm[i:i + 32]
                        opt.zero_grad()
                        loss = torch.mean((circuit(Xa_t[idx], w) - ya_t[idx]) ** 2)
                        loss.backward()
                        opt.step()
                        total += loss.item(); n += 1
                    sched.step(total / n)
                v = r2_on(circuit, Xv_t, y_v, w)
                t = r2_on(circuit, Xt_t, y_te, w)
                vs.append(v); ts.append(t)
                say(f"  QCNN {n_params}p lr={lr} seed={seed}: val={v:.4f} test={t:.4f} ({time.time()-t0:.0f}s)")
            per_lr[lr] = (np.mean(vs), np.mean(ts))
        best_lr = max(per_lr, key=lambda k: per_lr[k][0])   # chosen on validation only
        res_qcnn[nb].append(per_lr[best_lr][1])
        chosen_lr[nb].append(best_lr)
        say(f"  >> QCNN {n_params}p fold {fold}: chose lr={best_lr} "
            f"(val={per_lr[best_lr][0]:.4f}) test mean over 3 seeds={per_lr[best_lr][1]:.4f}")

say("\nFINAL (5-fold CV, QCNN = best of 2 lrs by validation, mean of 3 seeds; MLP as before)")
for h, nb in zip(MLP_H, QCNN_BLOCKS):
    q, m_ = np.array(res_qcnn[nb]), np.array(res_mlp[h])
    gap = m_ - q
    say(f"  QCNN {qcnn_params[nb]:3d}p: {q.mean():.4f} +/- {q.std():.4f} | "
        f"MLP {mlp_params[h]:3d}p: {m_.mean():.4f} +/- {m_.std():.4f} | "
        f"mean gap={gap.mean():+.4f} | QCNN lower in {(gap > 0).sum()}/5 folds | lrs={chosen_lr[nb]}")
