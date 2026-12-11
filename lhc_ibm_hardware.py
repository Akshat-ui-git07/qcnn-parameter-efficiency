import os
"""
LHC QCNN on IBM Quantum Hardware
Phase 1: Train in PennyLane simulation, save weights
Phase 2: Build equivalent Qiskit circuits with trained weights
Phase 3: Run on IBM hardware (50 test rows, 4096 shots)
Phase 4: Compare simulation vs hardware R²
"""

import time
import warnings
import numpy as np
import pandas as pd
import torch
import pennylane as qml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)

TOKEN = os.environ["IBM_QUANTUM_TOKEN"]  # set your own IBM Quantum API token as an environment variable
SHOTS = 4096
N_TEST = 50

LOG = open("lhc_hardware_log.txt", "a")
def say(s):
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()

# ========== PHASE 1: Train in simulation ==========
say("=== PHASE 1: Training in simulation ===")

dev = qml.device("default.qubit", wires=4)
NB = 4
N_PARAMS = 36

df = pd.read_csv('data_pp_ee-.csv')
X = df[['px1', 'py1']].values
y = df[['ptl1']].values

X_trv, X_te, y_trv, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
X_a, X_v, y_a, y_v = train_test_split(X_trv, y_trv, test_size=0.2, random_state=1)
sx = MinMaxScaler(feature_range=(0, np.pi)).fit(X_a)
sy = MinMaxScaler(feature_range=(-1, 1)).fit(y_a)
X_a_s = sx.transform(X_a)
X_te_s = sx.transform(X_te)
y_a_s = sy.transform(y_a).ravel()

def encode(x):
    qml.RY(x[:, 0], wires=0)
    qml.RY(x[:, 1], wires=1)
    qml.RY(x[:, 0], wires=2)
    qml.RY(x[:, 1], wires=3)

def conv(w, o):
    qml.CNOT(wires=[0, 1]); qml.RY(w[o], wires=0);   qml.RY(w[o+1], wires=1)
    qml.CNOT(wires=[1, 2]); qml.RY(w[o+2], wires=1); qml.RY(w[o+3], wires=2)
    qml.CNOT(wires=[2, 3]); qml.RY(w[o+4], wires=2); qml.RY(w[o+5], wires=3)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def circuit(x, w):
    encode(x)
    for k in range(NB):
        if k > 0 and k % 2 == 0:
            encode(x)
        conv(w, 6 * k)
    b = 6 * NB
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

Xa_t = torch.tensor(X_a_s)
ya_t = torch.tensor(y_a_s)
torch.manual_seed(0)
w = torch.nn.Parameter(torch.rand(N_PARAMS) * 2 * np.pi)
opt = torch.optim.Adam([w], lr=0.03)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)

t0 = time.time()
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
say(f"Training done ({time.time() - t0:.0f}s)")

trained_w = w.detach().numpy()
np.save("lhc_trained_weights.npy", trained_w)
say("Weights saved to lhc_trained_weights.npy")

# Pick 50 random test rows
np.random.seed(42)
hw_idx = np.random.choice(len(X_te_s), N_TEST, replace=False)
X_hw = X_te_s[hw_idx]
y_hw = y_te[hw_idx]

# Simulation predictions on those 50 rows
with torch.no_grad():
    sim_raw = circuit(torch.tensor(X_hw), w).numpy()
sim_pred = sy.inverse_transform(sim_raw.reshape(-1, 1))
sim_r2 = r2_score(y_hw, sim_pred)
say(f"Simulation R² on {N_TEST} test rows: {sim_r2:.4f}")

# ========== PHASE 2: Build Qiskit circuits ==========
say("\n=== PHASE 2: Building Qiskit circuits ===")

def build_qiskit_circuit(x_row, wt):
    qc = QuantumCircuit(4)

    def qk_encode(qc, x):
        qc.ry(float(x[0]), 0)
        qc.ry(float(x[1]), 1)
        qc.ry(float(x[0]), 2)
        qc.ry(float(x[1]), 3)

    def qk_conv(qc, w, o):
        qc.cx(0, 1); qc.ry(float(w[o]), 0);     qc.ry(float(w[o + 1]), 1)
        qc.cx(1, 2); qc.ry(float(w[o + 2]), 1);  qc.ry(float(w[o + 3]), 2)
        qc.cx(2, 3); qc.ry(float(w[o + 4]), 2);  qc.ry(float(w[o + 5]), 3)

    qk_encode(qc, x_row)
    for k in range(4):
        if k > 0 and k % 2 == 0:
            qk_encode(qc, x_row)
        qk_conv(qc, wt, 6 * k)

    b = 24
    qc.cx(1, 0); qc.cx(3, 2)
    for i in range(4):
        qc.ry(float(wt[b + i]), i)
    qc.cx(0, 1); qc.cx(2, 3)
    for i in range(4):
        qc.ry(float(wt[b + 4 + i]), i)
    qc.cx(1, 2)
    for i in range(4):
        qc.ry(float(wt[b + 8 + i]), i)

    qc.measure_all()
    return qc

circuits = [build_qiskit_circuit(X_hw[i], trained_w) for i in range(N_TEST)]
say(f"Built {len(circuits)} circuits ({circuits[0].depth()} gates deep before transpilation)")

# ========== PHASE 3: Run on IBM hardware ==========
say("\n=== PHASE 3: Submitting to IBM hardware ===")

service = QiskitRuntimeService(channel="ibm_quantum_platform", token=TOKEN)
backend = service.least_busy(operational=True, simulator=False, min_num_qubits=4)
say(f"Backend: {backend.name}")

pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
transpiled = pm.run(circuits)
say(f"Transpiled. Depth of first circuit: {transpiled[0].depth()}")

sampler = Sampler(backend)
job = sampler.run(transpiled, shots=SHOTS)
say(f"Job submitted: {job.job_id()}")
say("Waiting for results (may take 5-30 minutes in queue)...")

result = job.result()
say("Results received!")

# ========== PHASE 4: Process results ==========
say("\n=== PHASE 4: Processing results ===")

hw_expvals = []
for i in range(N_TEST):
    # Get counts from the result
    # Qubit 0 is the rightmost bit in Qiskit's little-endian convention
    pub_result = result[i]
    # Try different ways to access counts (API varies by version)
    try:
        counts = pub_result.data.meas.get_counts()
    except AttributeError:
        try:
            counts = pub_result.data.c.get_counts()
        except AttributeError:
            counts = pub_result.join_data().get_counts()

    # Compute <Z> on qubit 0 (rightmost bit)
    n0, n1 = 0, 0
    for bitstring, count in counts.items():
        if bitstring[-1] == "0":
            n0 += count
        else:
            n1 += count
    expval = (n0 - n1) / (n0 + n1)
    hw_expvals.append(expval)
    if i < 5 or i == N_TEST - 1:
        say(f"  row {i}: sim={sim_raw[i]:.4f}  hw={expval:.4f}  diff={abs(sim_raw[i] - expval):.4f}")

hw_raw = np.array(hw_expvals)
hw_pred = sy.inverse_transform(hw_raw.reshape(-1, 1))
hw_r2 = r2_score(y_hw, hw_pred)

say(f"\n{'=' * 50}")
say(f"FINAL COMPARISON ({N_TEST} test rows)")
say(f"  Simulation R²: {sim_r2:.4f}")
say(f"  Hardware R²:    {hw_r2:.4f}")
say(f"  Drop:           {sim_r2 - hw_r2:.4f}")
say(f"  Backend:        {backend.name}")
say(f"  Shots/circuit:  {SHOTS}")
say(f"  Circuit depth (transpiled): {transpiled[0].depth()}")
say(f"{'=' * 50}")

# Save raw data for the paper
np.savez("lhc_hardware_results.npz",
         sim_raw=sim_raw, hw_raw=hw_raw,
         y_true=y_hw.ravel(), sim_pred=sim_pred.ravel(), hw_pred=hw_pred.ravel())
say("Raw data saved to lhc_hardware_results.npz")
