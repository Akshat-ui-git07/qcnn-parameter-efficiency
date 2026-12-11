import torch
import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score

torch.set_default_dtype(torch.float64)
dev = qml.device("default.qubit", wires=4)
N_PARAMS = 36

# ---------- data (same split rules as every earlier run) ----------
df = pd.read_csv('airfoil_self_noise.dat', sep='\t', header=None)
X = df.iloc[:, 0:5].values
y = df.iloc[:, 5].values.reshape(-1, 1)

X_trv, X_te, y_trv, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
X_a, X_v, y_a, y_v = train_test_split(X_trv, y_trv, test_size=0.2, random_state=1)

sx = MinMaxScaler(feature_range=(0, np.pi))
sy = MinMaxScaler(feature_range=(-1, 1))
X_a_t = torch.tensor(sx.fit_transform(X_a))
X_v_t = torch.tensor(sx.transform(X_v))
X_te_t = torch.tensor(sx.transform(X_te))
y_a_s = torch.tensor(sy.fit_transform(y_a)).squeeze()

# ---------- circuit: the same 36-parameter QCNN used on Airfoil ----------
def conv(w, o):
    qml.CNOT(wires=[0, 1]); qml.RY(w[o], wires=0);   qml.RY(w[o+1], wires=1)
    qml.CNOT(wires=[1, 2]); qml.RY(w[o+2], wires=1); qml.RY(w[o+3], wires=2)
    qml.CNOT(wires=[2, 3]); qml.RY(w[o+4], wires=2); qml.RY(w[o+5], wires=3)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def circuit(x, w):
    qml.RY(x[:, 0], wires=0)
    qml.RY(x[:, 1], wires=1)
    qml.RY(x[:, 2], wires=2)
    qml.RY(x[:, 3], wires=3)
    qml.RX(x[:, 4], wires=0)
    for k in range(4):
        conv(w, 6 * k)
    qml.CNOT(wires=[1, 0]); qml.CNOT(wires=[3, 2])
    for i in range(4):
        qml.RY(w[24 + i], wires=i)
    qml.CNOT(wires=[0, 1]); qml.CNOT(wires=[2, 3])
    for i in range(4):
        qml.RY(w[28 + i], wires=i)
    qml.CNOT(wires=[1, 2])
    for i in range(4):
        qml.RY(w[32 + i], wires=i)
    return qml.expval(qml.PauliZ(0))

def r2_on(Xt, y_true, w):
    with torch.no_grad():
        pred = sy.inverse_transform(circuit(Xt, w).numpy().reshape(-1, 1))
    return r2_score(y_true, pred)

def train(seed, X_t, y_t, epochs, lr, batch=32):
    torch.manual_seed(seed)
    w = torch.nn.Parameter(torch.rand(N_PARAMS) * 2 * np.pi)
    opt = torch.optim.Adam([w], lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    for epoch in range(epochs):
        perm = torch.randperm(len(X_t))
        total, n = 0.0, 0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = torch.mean((circuit(X_t[idx], w) - y_t[idx]) ** 2)
            loss.backward()
            opt.step()
            total += loss.item(); n += 1
        sched.step(total / n)
    return w.detach()

# ---------- TEST 1: same seed twice (is the machine adding noise?) ----------
print("TEST 1: same seed, run twice (60 epochs each)")
w1 = train(0, X_a_t, y_a_s, 60, 0.01)
w2 = train(0, X_a_t, y_a_s, 60, 0.01)
print(f"  test R2 run 1 = {r2_on(X_te_t, y_te, w1):.10f}")
print(f"  test R2 run 2 = {r2_on(X_te_t, y_te, w2):.10f}")
print(f"  largest weight difference = {(w1 - w2).abs().max().item():.3e}")

# ---------- TEST 2: train vs validation vs test R2 ----------
print("\nTEST 2: train / validation / test R2 (seed 0, 150 epochs, lr 0.01)")
w = train(0, X_a_t, y_a_s, 150, 0.01)
print(f"  train R2 = {r2_on(X_a_t, y_a, w):.4f}")
print(f"  val   R2 = {r2_on(X_v_t, y_v, w):.4f}")
print(f"  test  R2 = {r2_on(X_te_t, y_te, w):.4f}")

# ---------- TEST 3: gradient check (is backprop correct?) ----------
print("\nTEST 3: gradient check, backprop vs finite difference")
wg = (torch.rand(N_PARAMS) * 2 * np.pi).requires_grad_(True)
Xb, yb = X_a_t[:8], y_a_s[:8]
loss = torch.mean((circuit(Xb, wg) - yb) ** 2)
loss.backward()
worst = 0.0
for k in range(6):
    e = torch.zeros(N_PARAMS); e[k] = 1e-6
    with torch.no_grad():
        lp = torch.mean((circuit(Xb, wg + e) - yb) ** 2)
        lm = torch.mean((circuit(Xb, wg - e) - yb) ** 2)
    fd = ((lp - lm) / 2e-6).item()
    worst = max(worst, abs(fd - wg.grad[k].item()))
print(f"  largest gradient difference over 6 weights = {worst:.3e}")

# ---------- TEST 4: can the circuit memorise 64 samples? ----------
print("\nTEST 4: overfit test on 64 training samples (500 epochs)")
Xs, ys = X_a_t[:64], y_a_s[:64]
ws = train(0, Xs, ys, 500, 0.02, batch=64)
print(f"  R2 on those same 64 samples = {r2_on(Xs, y_a[:64], ws):.4f}")
