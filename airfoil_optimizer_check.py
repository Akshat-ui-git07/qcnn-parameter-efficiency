import time
import warnings
import torch
import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
dev = qml.device("default.qubit", wires=4)

df = pd.read_csv('airfoil_self_noise.dat', sep='\t', header=None)
X = df.iloc[:, 0:5].values
y = df.iloc[:, 5].values.reshape(-1, 1)

X_trv, X_te, y_trv, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
X_a, X_v, y_a, y_v = train_test_split(X_trv, y_trv, test_size=0.2, random_state=1)
sx = MinMaxScaler(feature_range=(0, np.pi))
sy = MinMaxScaler(feature_range=(-1, 1))
Xa_t = torch.tensor(sx.fit_transform(X_a))
Xv_t = torch.tensor(sx.transform(X_v))
Xt_t = torch.tensor(sx.transform(X_te))
ya_t = torch.tensor(sy.fit_transform(y_a).ravel())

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

def r2_on(circuit, Xt, y_true, w):
    with torch.no_grad():
        p = sy.inverse_transform(circuit(Xt, w).numpy().reshape(-1, 1))
    return r2_score(y_true, p)

n_blocks = 8
n_params = 6 * n_blocks + 12   # 60 params
circuit = make_circuit(n_blocks)
EPOCHS = 200
CHECK = [50, 100, 150, 200]

setups = {
    "A const lr 0.01":          dict(lr=0.01,  sched=None),
    "B const lr 0.003":         dict(lr=0.003, sched=None),
    "C const lr 0.03":          dict(lr=0.03,  sched=None),
    "D slow decay, floor 0.001": dict(lr=0.01, sched="slow"),
}

summary = {}
for name, cfg in setups.items():
    t0 = time.time()
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.rand(n_params) * 2 * np.pi)
    opt = torch.optim.Adam([w], lr=cfg["lr"])
    sched = None
    if cfg["sched"] == "slow":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.5, patience=50, min_lr=0.001)
    print(f"--- {name} ---", flush=True)
    for epoch in range(1, EPOCHS + 1):
        perm = torch.randperm(len(Xa_t))
        total, n = 0.0, 0
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = torch.mean((circuit(Xa_t[idx], w) - ya_t[idx]) ** 2)
            loss.backward()
            opt.step()
            total += loss.item(); n += 1
        if sched is not None:
            sched.step(total / n)
        if epoch in CHECK:
            v = r2_on(circuit, Xv_t, y_v, w)
            t = r2_on(circuit, Xt_t, y_te, w)
            print(f"  epoch {epoch}: train_loss={total/n:.5f} val={v:.4f} test={t:.4f} "
                  f"lr={opt.param_groups[0]['lr']:.5f}", flush=True)
    summary[name] = (v, t)
    print(f"  done ({time.time()-t0:.0f}s)\n", flush=True)

print("SUMMARY (60 params, seed 0, final epoch)   baseline val=0.6980 (scheduler, 150 epochs)")
for name, (v, t) in summary.items():
    print(f"  {name:28s} val={v:.4f} test={t:.4f}  val-vs-baseline={v-0.6980:+.4f}")
