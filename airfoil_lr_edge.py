import time
import warnings
import torch
import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
dev = qml.device("default.qubit", wires=4)

LOG = open("airfoil_lr_edge_log.txt", "a")
def say(s):
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()

df = pd.read_csv('airfoil_self_noise.dat', sep='\t', header=None)
X = df.iloc[:, 0:5].values
y = df.iloc[:, 5].values.reshape(-1, 1)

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

NB = 8
n_params = 6 * NB + 12   # 60
circuit = make_circuit(NB)
LR = 0.1
BASE_VAL = [0.7090, 0.7223, 0.7187, 0.7313, 0.7582]   # lr 0.03, from airfoil_cv2 log
BASE_TEST = [0.7446, 0.6997, 0.7443, 0.7345, 0.6591]

wins, new_val, new_test = 0, [], []
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for fold, (tv_idx, te_idx) in enumerate(kf.split(X)):
    X_tv, y_tv = X[tv_idx], y[tv_idx]
    X_te, y_te = X[te_idx], y[te_idx]
    X_a, X_v, y_a, y_v = train_test_split(X_tv, y_tv, test_size=0.2, random_state=1)
    sx = MinMaxScaler(feature_range=(0, np.pi)).fit(X_a)
    sy = MinMaxScaler(feature_range=(-1, 1)).fit(y_a)
    Xa_t = torch.tensor(sx.transform(X_a)); Xv_t = torch.tensor(sx.transform(X_v))
    Xt_t = torch.tensor(sx.transform(X_te)); ya_t = torch.tensor(sy.transform(y_a).ravel())

    def r2_on(Xt, y_true, w):
        with torch.no_grad():
            p = sy.inverse_transform(circuit(Xt, w).numpy().reshape(-1, 1))
        return r2_score(y_true, p)

    vs, ts = [], []
    for seed in [fold, fold + 100, fold + 200]:
        t0 = time.time()
        torch.manual_seed(seed)
        w = torch.nn.Parameter(torch.rand(n_params) * 2 * np.pi)
        opt = torch.optim.Adam([w], lr=LR)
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
        v, t = r2_on(Xv_t, y_v, w), r2_on(Xt_t, y_te, w)
        vs.append(v); ts.append(t)
        say(f"  fold {fold} QCNN 60p lr={LR} seed={seed}: val={v:.4f} test={t:.4f} ({time.time()-t0:.0f}s)")
    new_val.append(np.mean(vs)); new_test.append(np.mean(ts))
    win = np.mean(vs) > BASE_VAL[fold]
    wins += int(win)
    say(f">> fold {fold}: lr 0.1 val={np.mean(vs):.4f} vs lr 0.03 val={BASE_VAL[fold]:.4f} -> {'WIN' if win else 'no'}")

say(f"\nSUMMARY: lr 0.1 beat lr 0.03 on validation in {wins}/5 folds (need >=4 to extend grid)")
say(f"  val  mean: lr0.1={np.mean(new_val):.4f} vs lr0.03={np.mean(BASE_VAL):.4f}")
say(f"  test mean: lr0.1={np.mean(new_test):.4f} vs lr0.03={np.mean(BASE_TEST):.4f}  (report only, not for selection)")