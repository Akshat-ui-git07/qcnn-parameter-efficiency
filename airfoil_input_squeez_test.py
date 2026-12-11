import warnings
import torch
import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
dev = qml.device("default.qubit", wires=4)
N_PARAMS = 36
names = ["frequency", "angle of attack", "chord length",
         "free-stream velocity", "suction-side thickness"]

df = pd.read_csv('airfoil_self_noise.dat', sep='\t', header=None)
X = df.iloc[:, 0:5].values
y = df.iloc[:, 5].values.reshape(-1, 1)

X_trv, X_te, y_trv, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
X_a, X_v, y_a, y_v = train_test_split(X_trv, y_trv, test_size=0.2, random_state=1)

# choose the input to drop using TRAINING data only
rf = RandomForestRegressor(n_estimators=100, random_state=0).fit(X_a, y_a.ravel())
imp = rf.feature_importances_
for n, v in zip(names, imp):
    print(f"  importance {n}: {v:.3f}")
drop = int(np.argmin(imp))
keep4 = [i for i in range(5) if i != drop]
print("Dropped (least important):", names[drop], "| kept:", [names[i] for i in keep4])

sy = MinMaxScaler(feature_range=(-1, 1))
y_a_s = sy.fit_transform(y_a).ravel()

def scaled(cols):
    sx = MinMaxScaler(feature_range=(0, np.pi))
    return (sx.fit_transform(X_a[:, cols]),
            sx.transform(X_v[:, cols]),
            sx.transform(X_te[:, cols]))

def mlp_stats(cols, h):
    Xa, Xv, Xt = scaled(cols)
    mem, val, test = [], [], []
    for s in range(5):
        m = MLPRegressor(hidden_layer_sizes=(h,), activation="tanh",
                         learning_rate_init=0.01, max_iter=3000, random_state=s)
        m.fit(Xa[:64], y_a_s[:64])
        mem.append(r2_score(y_a[:64], sy.inverse_transform(m.predict(Xa[:64]).reshape(-1, 1))))
        m = MLPRegressor(hidden_layer_sizes=(h,), activation="tanh",
                         learning_rate_init=0.01, max_iter=3000, random_state=s)
        m.fit(Xa, y_a_s)
        val.append(r2_score(y_v, sy.inverse_transform(m.predict(Xv).reshape(-1, 1))))
        test.append(r2_score(y_te, sy.inverse_transform(m.predict(Xt).reshape(-1, 1))))
    n = sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_)
    return n, np.mean(mem), np.mean(val), np.mean(test), np.std(test)

print("\nCLASSICAL MLP (tanh, lr 0.01, 5 restarts)")
for label, cols, h in [("5 inputs, h=5", list(range(5)), 5), ("4 inputs, h=6", keep4, 6)]:
    n, mem, val, test, sd = mlp_stats(cols, h)
    print(f"  {label} ({n} params): memorize-64 R2={mem:.4f}  val={val:.4f}  test={test:.4f} sd={sd:.4f}")

# ---------- QCNN on the 4 kept inputs ----------
def conv(w, o):
    qml.CNOT(wires=[0, 1]); qml.RY(w[o], wires=0);   qml.RY(w[o+1], wires=1)
    qml.CNOT(wires=[1, 2]); qml.RY(w[o+2], wires=1); qml.RY(w[o+3], wires=2)
    qml.CNOT(wires=[2, 3]); qml.RY(w[o+4], wires=2); qml.RY(w[o+5], wires=3)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def circuit(x, w):
    for i in range(4):
        qml.RY(x[:, i], wires=i)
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

Xa4, Xv4, Xt4 = scaled(keep4)
Xa_t, Xv_t, Xt_t = (torch.tensor(a) for a in (Xa4, Xv4, Xt4))
ya_t = torch.tensor(y_a_s)

def r2_on(Xt, y_true, w):
    with torch.no_grad():
        p = sy.inverse_transform(circuit(Xt, w).numpy().reshape(-1, 1))
    return r2_score(y_true, p)

def train(seed, epochs=150, lr=0.01):
    torch.manual_seed(seed)
    w = torch.nn.Parameter(torch.rand(N_PARAMS) * 2 * np.pi)
    opt = torch.optim.Adam([w], lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    for epoch in range(epochs):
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
    return w.detach()

print("\nQCNN, 4 inputs, 36 params, lr 0.01, 150 epochs")
vals, tests = [], []
for seed in range(3):
    w = train(seed)
    v, t = r2_on(Xv_t, y_v, w), r2_on(Xt_t, y_te, w)
    vals.append(v); tests.append(t)
    print(f"  seed {seed}: val={v:.4f} test={t:.4f}", flush=True)
print(f"  QCNN 4 inputs: val mean={np.mean(vals):.4f} test mean={np.mean(tests):.4f} sd={np.std(tests):.4f}")
print("\nFor reference, earlier QCNN with 5 inputs: test 0.658 +/- 0.017 (5 seeds)")
