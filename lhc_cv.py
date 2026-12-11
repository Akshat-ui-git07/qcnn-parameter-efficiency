import sys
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

LOG = open("lhc_cv_log.txt", "a")
def say(s):
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()

df = pd.read_csv('data_pp_ee-.csv')
X = df[['px1', 'py1']].values
y = df[['ptl1']].values
say(f"LHC: X {X.shape}, y {y.shape}")

def encode(x):
    qml.RY(x[:, 0], wires=0)
    qml.RY(x[:, 1], wires=1)
    qml.RY(x[:, 0], wires=2)
    qml.RY(x[:, 1], wires=3)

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

NB = 4
N_PARAMS = 6 * NB + 12   # 36
circuit = make_circuit(NB)

def prepare(X_tv, y_tv, X_te, y_te):
    X_a, X_v, y_a, y_v = train_test_split(X_tv, y_tv, test_size=0.2, random_state=1)
    sx = MinMaxScaler(feature_range=(0, np.pi)).fit(X_a)
    sy = MinMaxScaler(feature_range=(-1, 1)).fit(y_a)
    return dict(X_a=sx.transform(X_a), X_v=sx.transform(X_v), X_t=sx.transform(X_te),
                y_a=sy.transform(y_a).ravel(), y_v=y_v, y_t=y_te, sy=sy)

def train_qcnn(D, lr, seed, epochs=150):
    Xa, ya = torch.tensor(D["X_a"]), torch.tensor(D["y_a"])
    torch.manual_seed(seed)
    w = torch.nn.Parameter(torch.rand(N_PARAMS) * 2 * np.pi)
    opt = torch.optim.Adam([w], lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    for epoch in range(epochs):
        perm = torch.randperm(len(Xa))
        total, n = 0.0, 0
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = torch.mean((circuit(Xa[idx], w) - ya[idx]) ** 2)
            loss.backward()
            opt.step()
            total += loss.item(); n += 1
        sched.step(total / n)
    def r2(Xs, y_true):
        with torch.no_grad():
            p = D["sy"].inverse_transform(circuit(torch.tensor(Xs), w).numpy().reshape(-1, 1))
        return r2_score(y_true, p)
    return r2(D["X_v"], D["y_v"]), r2(D["X_t"], D["y_t"])

# ================= STAGE 1: GATE (single split, 5 seeds, lr 0.01) =================
say("=== STAGE 1: GATE (new circuit vs old 0.949) ===")
X_trv, X_te, y_trv, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
D = prepare(X_trv, y_trv, X_te, y_te)
gate_vals, gate_tests = [], []
for seed in range(5):
    t0 = time.time()
    v, t = train_qcnn(D, 0.01, seed)
    gate_vals.append(v); gate_tests.append(t)
    say(f"  gate seed {seed}: val={v:.4f} test={t:.4f} ({time.time()-t0:.0f}s)")
gate_mean = np.mean(gate_tests)
say(f"GATE: test mean={gate_mean:.4f} sd={np.std(gate_tests):.4f} (old circuit: 0.9490 +/- 0.0070; need >= 0.92)")
if gate_mean < 0.92:
    say("GATE FAILED: this circuit is weaker than the old one. Stopping. Do not run cross-validation on it.")
    sys.exit(0)
say("GATE PASSED. Starting cross-validation.\n")

# ================= STAGE 2: 5-FOLD CROSS-VALIDATION =================
MLP_SIZES = {"MLP-13": (3,), "MLP-37": (9,), "MLP-49": (12,), "MLP-3300": (55, 55)}
LRS = [0.01, 0.03, 0.1]
res_mlp = {k: [] for k in MLP_SIZES}
mlp_n = {}
res_q, chosen = [], []

kf = KFold(n_splits=5, shuffle=True, random_state=42)
for fold, (tv_idx, te_idx) in enumerate(kf.split(X)):
    say(f"=== FOLD {fold} ===")
    D = prepare(X[tv_idx], y[tv_idx], X[te_idx], y[te_idx])
    sy = D["sy"]

    for name, hid in MLP_SIZES.items():
        best = None
        for act in ["relu", "tanh"]:
            for lr in LRS:
                vs, ts = [], []
                for seed in range(5):
                    m = MLPRegressor(hidden_layer_sizes=hid, activation=act,
                                     learning_rate_init=lr, max_iter=3000, random_state=seed)
                    m.fit(D["X_a"], D["y_a"])
                    vs.append(r2_score(D["y_v"], sy.inverse_transform(m.predict(D["X_v"]).reshape(-1, 1))))
                    ts.append(r2_score(D["y_t"], sy.inverse_transform(m.predict(D["X_t"]).reshape(-1, 1))))
                if best is None or np.mean(vs) > best[0]:
                    best = (np.mean(vs), np.mean(ts), act, lr)
                mlp_n[name] = sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_)
        res_mlp[name].append(best[1])
        say(f"  {name} ({mlp_n[name]} params) [{best[2]} lr={best[3]}]: val={best[0]:.4f} test={best[1]:.4f}")

    per_lr = {}
    for lr in LRS:
        vs, ts = [], []
        for seed in [fold, fold + 100, fold + 200]:
            t0 = time.time()
            v, t = train_qcnn(D, lr, seed)
            vs.append(v); ts.append(t)
            say(f"  QCNN {N_PARAMS}p lr={lr} seed={seed}: val={v:.4f} test={t:.4f} ({time.time()-t0:.0f}s)")
        per_lr[lr] = (np.mean(vs), np.mean(ts))
    best_lr = max(per_lr, key=lambda k: per_lr[k][0])   # validation only
    res_q.append(per_lr[best_lr][1]); chosen.append(best_lr)
    say(f"  >> QCNN fold {fold}: chose lr={best_lr} (val={per_lr[best_lr][0]:.4f}) test={per_lr[best_lr][1]:.4f}")

say("\nFINAL (LHC 5-fold CV, every row tested once)")
q = np.array(res_q)
say(f"  QCNN {N_PARAMS}p: {q.mean():.4f} +/- {q.std():.4f}  lrs={chosen}")
for name in MLP_SIZES:
    m_ = np.array(res_mlp[name])
    gap = m_ - q
    tag = "  <-- size-matched" if name == "MLP-37" else ""
    say(f"  {name:9s} ({mlp_n[name]:4d}p): {m_.mean():.4f} +/- {m_.std():.4f} | "
        f"gap (MLP-QCNN)={gap.mean():+.4f} | QCNN lower in {(gap > 0).sum()}/5 folds{tag}")