# QCNN parameter efficiency vs. size-matched classical models

Code, logs and trained weights for the paper:

> **Parameter Efficiency of a Four-Qubit Quantum Convolutional Neural Network Against Size-Matched Classical Baselines: A Reconstruction Study**
> Akshat Verma (Independent Researcher, Dehradun Public School, India)

The LaTeX source of the paper is in `qcnn_paper.tex`.

## What this study does

Mahmood *et al.* ([arXiv:2608.28084](https://arxiv.org/abs/2608.28084)) reported that a 36-parameter QCNN nearly matched a 3,265-parameter classical CNN on simulated LHC collision data (R² = 0.9907 vs 1.000), but did not test a classical model of the same size. This repository rebuilds a 4-qubit, 36-parameter QCNN (our own design, since the original code was not available) and compares it with classical models of the same size on three regression datasets using 5-fold cross-validation, plus a small run on IBM quantum hardware.

## Main results (5-fold cross-validation, test R²)

| Dataset | Inputs per qubit | QCNN-36 | Same-size classical model |
|---|---|---|---|
| LHC | 0.5 | 0.9704 ± 0.0094 | MLP-37: 0.9339 ± 0.0082 · CNN-37: 0.9633 ± 0.0107 |
| Airfoil | 1.25 | 0.6166 ± 0.0517 | MLP-36: 0.7280 ± 0.0180 |
| Kin40k | 2.0 | 0.0577 ± 0.0269 | MLP-41: 0.4587 ± 0.0630 |

On LHC the QCNN beat the same-size MLP but tied the same-size CNN; it lost on Airfoil and failed on Kin40k. On `ibm_marrakesh` (50 LHC test rows, 4,096 shots) the QCNN's R² fell from 0.853 in simulation to 0.776. Full numbers and caveats are in the paper.

## Files

Each experiment has a script and the log it produced (logs are appended by the scripts, so some contain more than one run; the final summary block is the one reported).

| Paper section | Script | Log / output |
|---|---|---|
| LHC: gate check + 5-fold CV (QCNN, MLPs) | `lhc_cv.py` | `lhc_cv_log.txt` |
| LHC: size-matched CNN-37 control | `lhc_cnn.py` | `lhc_cnn_log.txt` |
| LHC: deep 37-parameter MLP control | `lhc_deep_control.py` | `lhc_deep_log.txt` |
| Hardware run (IBM `ibm_marrakesh`) | `lhc_ibm_hardware.py` | `lhc_hardware_log.txt`, `lhc_hardware_results.npz`, `lhc_trained_weights.npy` |
| Airfoil: 5-fold CV at 36/60/84 parameters | `airfoil_cv2.py` | `airfoil_cv2_log.txt` |
| Airfoil: learning-rate edge check (lr = 0.1) | `airfoil_lr_edge.py` | `airfoil_lr_edge_log.txt` |
| Airfoil diagnostics (epochs, optimizer, input squeeze, train/val/test) | `airfoil_epoch_check.py`, `airfoil_optimizer_check.py`, `airfoil_optimizer_check2.py`, `airfoil_input_squeez_test.py`, `airfoil_qcnn_diagnostics.py` | printed to console only (no saved logs) |
| Kin40k: 5-fold CV (5,000-row subsample) | `kin40k_cv.py` | `kin40k_cv_log.txt` |

## Data (not included; download and place next to the scripts)

| Dataset | File name the scripts expect | Source |
|---|---|---|
| LHC (simulated pp → e⁺e⁻) | `data_pp_ee-.csv` | [Kaggle: shirshmall/lhc-events-ppee-ppmumu](https://www.kaggle.com/datasets/shirshmall/lhc-events-ppee-ppmumu) |
| Airfoil Self-Noise | `airfoil_self_noise.dat` | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise) |
| Kin40k | `kin40k.csv` | [treforevans/uci_datasets](https://github.com/treforevans/uci_datasets) (`kin40k/data.csv.gz`, unzipped and renamed) |

## Running

```bash
pip install -r requirements.txt
python lhc_cv.py          # likewise for the other scripts
```

QCNN runs are slow on a classical simulator (minutes per training run). The hardware script needs your own IBM Quantum account: set the environment variable `IBM_QUANTUM_TOKEN` before running it.

## Notes and honest caveats

- The QCNN is our own circuit at the original parameter count, not the circuit of Mahmood *et al.*
- The script for the very first LHC circuit was lost; the replacement in `lhc_cv.py` had to pass a pre-set check (mean test R² ≥ 0.92; it scored 0.958) before cross-validation.
- An early script that accidentally gave the model the target as an input (data leakage, R² = 0.9921) was discarded and is not included.
- The author used Claude (Anthropic) to write the code, design the experiments and draft parts of the paper. The author ran all experiments.

## License

MIT (see `LICENSE`). Datasets keep their own licences.
