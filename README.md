# VQC Side-Channel Dummy-Trace Detection — Reproduction

Reproduction code for:

> **Park, S.; Son, Y.** *Sensitivity Analysis of Variational Quantum Classifiers
> for Identifying Dummy Power Traces in Side-Channel Analysis.*
> *Applied Sciences* **2026**, *16*, 3243. https://doi.org/10.3390/app16073243

The paper formulates **dummy-trace detection** (distinguishing *real* operations
from inserted *dummy* operations in power-based side-channel traces) as a binary
classification benchmark, and runs a controlled sensitivity analysis of a hybrid
quantum–classical **Variational Quantum Classifier (VQC)** under realistic
NISQ-era constraints (circuit depth, optimizer, scaling range, training-data
fraction, finite shots, and hardware noise).

This repository implements that full pipeline with **Qiskit** + **Qiskit
Machine Learning**, matching the paper's software versions.

---

## 1. Methodology → code mapping

| Paper element | Section / Eq. | Code |
|---|---|---|
| Dataset (SCADataset), 2-D features `(sequence, power)`, 80/20 split, DES 20% downsample | 3.2, 4.1, Table 2 | `vqc_sca/data.py` |
| Min–max scaling to `[0,1] / [0,π] / [0,2π] / [-π,π]` | Eq. 2–3 | `data.SCALING_RANGES`, `build_split(scaling_range=...)` |
| Circuit `U(x,θ)=U_RA(θ;R_RA)·U_ZZ(x;R_ZZ)` | Eq. 6 | `model.build_feature_map`, `model.build_ansatz` |
| ZZFeatureMap (full entanglement, reps `R_ZZ`) | Eq. 7 | `ZZFeatureMap(reps=R_ZZ, entanglement="full")` |
| RealAmplitudes ansatz (full entanglement, reps `R_RA`) | Eq. 8 | `RealAmplitudes(reps=R_RA, entanglement="full")` |
| Output rule `ŷ = argmax_c p_θ(y=c|x)` (parity interpretation) | Eq. 9 | qiskit-ml `VQC` (built-in) |
| Binary cross-entropy loss; L-BFGS-B / COBYLA / SPSA | 3.4 | `model.train_vqc`, `model.build_optimizer` |
| Finite-shot estimation `p̂(z|x)` | Eq. 10, 3.5 | `model.finite_shot_sampler` (`QMLSampler(shots=S)`) |
| Noisy execution `ρ_noisy = ε(ρ)`, ibm_fez model | Eq. 11–12, 4.6.2 | `noise.make_noise_model`, `noise.aer_noisy_sampler` |
| Metrics: accuracy / precision / recall / F1 | Eq. 13–16 | `metrics.classification_metrics` |
| Experiments (Tables 4–10, Figs 3–5) | Section 4 | `vqc_sca/experiments.py` |

### Faithfulness notes
- **Dataset.** The SCADataset CSV is auto-downloaded from
  [PLASS-Lab/SCADataset](https://github.com/PLASS-Lab/SCADataset) (paper ref. [54]).
  Grouping each algorithm's two sub-contexts (`*_plaintext` + `*_password`) and an
  80/20 stratified split reproduce Table 2 exactly (RSA 13,697; Hash 19,739; DES
  799,119 with the train portion downsampled to 20%).
- **Analytic vs. shots.** Training uses the analytic/statevector sampler
  (`QMLSampler(shots=None)`); shot/noise effects are evaluated *at inference time
  with the trained parameters frozen*, exactly as in Section 3.5. The trained
  `SamplerQNN` is cloned and its sampler swapped, so high-shot predictions
  converge to the analytic ones.
- **Noise model.** Reproducing ibm_fez's exact calibration needs IBM Quantum
  access. Instead an equivalent depolarizing + readout model is rebuilt from the
  error rates the paper reports in Table 9 (scale = 1.0 baseline) and scaled by
  the noise factor — yielding the same `e_1q / e_2q / e_ro` values per scale.
- **Classical baselines.** SVM and MLP use scikit-learn. The recurrent baselines
  (RNN / Bi-RNN, Table 10) use a tiny PyTorch model and are only run if `torch`
  is installed; otherwise they are reported as skipped.

---

## 2. Setup

```bash
pip install -r requirements.txt          # pins the paper's Qiskit versions
```

Software matches the paper's environment (Table 3): Qiskit 2.2.3,
Qiskit Machine Learning 0.9.0, Python 3.12+.

---

## 3. Usage

```bash
python run.py smoke                       # ~2-3 min wiring check
python run.py depth      --algo RSA       # Table 4 / Fig 3
python run.py optimizer  --algo RSA       # Table 5 / Fig 4
python run.py fraction   --algo RSA       # Table 6
python run.py scaling    --algo RSA       # Table 7
python run.py shots      --algo RSA       # Table 8
python run.py noise      --algo RSA       # Table 9 / Fig 5
python run.py classical  --algo RSA       # Table 10
python run.py all        --algo RSA       # everything
```

Results are written as CSV to `results/`.

### Speed vs. fidelity (`--max-per-class`)

VQC training cost scales with the number of training samples (each L-BFGS-B step
runs parameter-shift gradients over the full set). To keep runs tractable the
data is capped to a **balanced N samples per class** (default `400`).

```bash
python run.py depth --algo RSA --max-per-class 2000   # closer to paper scale, slower
python run.py depth --algo RSA --max-per-class 0       # full paper-scale data (very slow)
```

The paper uses the full per-context data (thousands of samples per class) and
reports F1 ≈ 0.89 at the reference configuration `(R_ZZ, R_RA) = (1, 2)`,
`[0,2π]` scaling, L-BFGS-B. With small caps the *qualitative trends* hold but
absolute scores are lower and noisier; increase `--max-per-class` to approach the
paper's numbers.

---

## 4. Layout

```
vqc_sca/
  data.py          # SCADataset loading, features, split, min-max scaling
  model.py         # ZZFeatureMap + RealAmplitudes VQC, optimizers, training
  noise.py         # finite-shot & ibm_fez-derived noisy inference
  metrics.py       # accuracy / precision / recall / F1
  classical.py     # SVM, MLP, RNN, Bi-RNN baselines (Table 10)
  experiments.py   # drivers for Tables 4-10 / Figures 3-5
run.py             # command-line entry point
data/              # SCADataset.csv (auto-downloaded)
results/           # output CSVs
```
