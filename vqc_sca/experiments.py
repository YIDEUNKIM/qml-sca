"""Experiment drivers reproducing paper Section 4 (Tables 4-10, Figures 3-5).

Each function returns a pandas DataFrame and (optionally) writes it to results/.
A reference configuration is fixed throughout, following the paper's
one-factor-at-a-time strategy (Section 3.1):

    reference depth          (R_ZZ, R_RA) = (1, 2)
    reference scaling range   [0, 2pi]
    reference optimizer        L-BFGS-B
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import classical
from .data import SCALING_RANGES, build_split, load_raw
from .metrics import classification_metrics
from .model import exact_sampler, finite_shot_sampler, predict, train_vqc
from .noise import aer_noisy_sampler, infer_predict

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Reference configuration (paper Section 3.1 / 4.x).
REF_RZZ, REF_RRA = 1, 2
REF_SCALE = "[0,2pi]"
REF_OPT = "L-BFGS-B"


def _save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    df.to_csv(path, index=False)
    print(f"[saved] {path}")
    return df


def _train_eval(split, *, r_zz, r_ra, optimizer, maxiter=None, seed=42):
    """Train one VQC and evaluate on the test set (ideal statevector)."""
    tr = train_vqc(
        split.X_train, split.y_train,
        r_zz=r_zz, r_ra=r_ra, optimizer=optimizer, maxiter=maxiter, seed=seed,
    )
    pred = predict(tr.vqc, split.X_test)
    metrics = classification_metrics(split.y_test, pred)
    metrics.update(iterations=tr.iterations, time_s=tr.train_time)
    return metrics, tr


# --------------------------------------------------------------------------- #
# Section 4.2 -- Circuit depth (Table 4, Figure 3)
# --------------------------------------------------------------------------- #
def exp_circuit_depth(algorithm="RSA", *, max_per_class=400, seed=42, df=None):
    split = build_split(algorithm, REF_SCALE, max_per_class=max_per_class, seed=seed, df=df)
    print(f"[circuit_depth] {split.summary()}")
    rows = []
    for r_zz in (1, 2):
        for r_ra in (1, 2, 3):
            m, _ = _train_eval(split, r_zz=r_zz, r_ra=r_ra, optimizer=REF_OPT, seed=seed)
            rows.append({"algorithm": algorithm, "R_ZZ": r_zz, "R_RA": r_ra, **m})
            print(f"  R_ZZ={r_zz} R_RA={r_ra}  acc={m['accuracy']:.3f} f1={m['f1']:.3f}")
    return _save(pd.DataFrame(rows), f"table4_circuit_depth_{algorithm}.csv")


# --------------------------------------------------------------------------- #
# Section 4.3 -- Optimizer sensitivity (Table 5, Figure 4)
# --------------------------------------------------------------------------- #
def exp_optimizer(algorithm="RSA", *, max_per_class=400, seeds=(42, 43, 44), df=None):
    rows = []
    loss_histories = {}
    for opt in ("L-BFGS-B", "COBYLA", "SPSA"):
        per_seed = []
        for seed in seeds:
            split = build_split(algorithm, REF_SCALE, max_per_class=max_per_class, seed=seed, df=df)
            m, tr = _train_eval(split, r_zz=REF_RZZ, r_ra=REF_RRA, optimizer=opt, seed=seed)
            per_seed.append(m)
            loss_histories.setdefault(opt, tr.loss_history)
        rows.append(_aggregate(opt, per_seed))
        print(f"  {opt:10s} acc={rows[-1]['accuracy_mean']:.3f} f1={rows[-1]['f1_mean']:.3f}")
    df_out = _save(pd.DataFrame(rows), f"table5_optimizer_{algorithm}.csv")
    return df_out, loss_histories


# --------------------------------------------------------------------------- #
# Section 4.4 -- Training-data fraction (Table 6)
# --------------------------------------------------------------------------- #
def exp_train_fraction(algorithm="RSA", *, max_per_class=400, seeds=(42, 43, 44),
                       fractions=(0.5, 0.2, 0.1), df=None):
    rows = []
    for opt in ("L-BFGS-B", "COBYLA", "SPSA"):
        for frac in fractions:
            per_seed = []
            for seed in seeds:
                split = build_split(
                    algorithm, REF_SCALE, train_fraction=frac,
                    max_per_class=max_per_class, seed=seed, df=df,
                )
                m, _ = _train_eval(split, r_zz=REF_RZZ, r_ra=REF_RRA, optimizer=opt, seed=seed)
                per_seed.append(m)
            agg = _aggregate(opt, per_seed)
            agg["train_fraction"] = frac
            rows.append(agg)
            print(f"  {opt:10s} frac={frac}  acc={agg['accuracy_mean']:.3f} f1={agg['f1_mean']:.3f}")
    return _save(pd.DataFrame(rows), f"table6_train_fraction_{algorithm}.csv")


# --------------------------------------------------------------------------- #
# Section 4.5 -- Scaling-range sensitivity (Table 7)
# --------------------------------------------------------------------------- #
def exp_scaling_range(algorithm="RSA", *, max_per_class=400, seed=42, df=None):
    rows = []
    for srange in SCALING_RANGES:
        split = build_split(algorithm, srange, max_per_class=max_per_class, seed=seed, df=df)
        m, _ = _train_eval(split, r_zz=REF_RZZ, r_ra=REF_RRA, optimizer=REF_OPT, seed=seed)
        rows.append({"scaling_range": srange, **m})
        print(f"  {srange:9s} acc={m['accuracy']:.3f} f1={m['f1']:.3f}")
    return _save(pd.DataFrame(rows), f"table7_scaling_range_{algorithm}.csv")


# --------------------------------------------------------------------------- #
# Section 4.6.1 -- Finite-shot sensitivity (Table 8)
# --------------------------------------------------------------------------- #
def exp_finite_shot(algorithm="RSA", *, max_per_class=400, seed=42,
                    shot_budgets=(16, 32, 64, 128, 256, 512, 1024),
                    infer_seeds=(0, 1, 2, 3, 4), df=None):
    split = build_split(algorithm, REF_SCALE, max_per_class=max_per_class, seed=seed, df=df)
    print(f"[finite_shot] {split.summary()}")
    # Train once, ideally; reuse fixed weights for all shot budgets (Section 3.5).
    tr = train_vqc(split.X_train, split.y_train, r_zz=REF_RZZ, r_ra=REF_RRA,
                   optimizer=REF_OPT, seed=seed)
    ideal_pred = predict(tr.vqc, split.X_test)
    ideal = classification_metrics(split.y_test, ideal_pred)
    rows = [{"shots": "Ideal", "accuracy_mean": ideal["accuracy"], "accuracy_std": 0.0,
             "f1_mean": ideal["f1"], "f1_std": 0.0,
             "accuracy_min": ideal["accuracy"], "accuracy_max": ideal["accuracy"],
             "f1_min": ideal["f1"], "f1_max": ideal["f1"]}]
    print(f"  Ideal     acc={ideal['accuracy']:.3f} f1={ideal['f1']:.3f}")

    for shots in shot_budgets:
        accs, f1s = [], []
        for s in infer_seeds:
            sampler = finite_shot_sampler(shots, seed=1000 + s)
            qnn_pred = _qnn_predict(tr, split.X_test, sampler)
            m = classification_metrics(split.y_test, qnn_pred)
            accs.append(m["accuracy"]); f1s.append(m["f1"])
        rows.append(_shot_row(shots, accs, f1s))
        print(f"  shots={shots:<5d} acc={rows[-1]['accuracy_mean']:.3f}"
              f"+/-{rows[-1]['accuracy_std']:.3f}  f1={rows[-1]['f1_mean']:.3f}")
    return _save(pd.DataFrame(rows), f"table8_finite_shot_{algorithm}.csv")


# --------------------------------------------------------------------------- #
# Section 4.6.2 -- Noise-scale sweep (Table 9, Figure 5)
# --------------------------------------------------------------------------- #
def exp_noise(algorithm="RSA", *, max_per_class=300, seed=42,
              shot_budgets=(16, 32, 64, 256, 1024),
              scales=(0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0),
              infer_seed=0, df=None):
    split = build_split(algorithm, REF_SCALE, max_per_class=max_per_class, seed=seed, df=df)
    print(f"[noise] {split.summary()}")
    tr = train_vqc(split.X_train, split.y_train, r_zz=REF_RZZ, r_ra=REF_RRA,
                   optimizer=REF_OPT, seed=seed)
    rows = []
    for shots in shot_budgets:
        for scale in scales:
            sampler, rates = aer_noisy_sampler(shots, scale=scale, seed=1000 + infer_seed)
            pred = _qnn_predict(tr, split.X_test, sampler, basis_transpile=True)
            m = classification_metrics(split.y_test, pred)
            rows.append({"shots": shots, "scale": scale, "accuracy": m["accuracy"],
                         "f1": m["f1"], **rates})
        print(f"  shots={shots:<5d} done (scales {scales[0]}..{scales[-1]})")
    return _save(pd.DataFrame(rows), f"table9_noise_{algorithm}.csv")


# --------------------------------------------------------------------------- #
# Section 4.6.3 -- Classical baselines vs VQC (Table 10)
# --------------------------------------------------------------------------- #
def exp_classical(algorithm="RSA", *, max_per_class=400, seeds=(42, 43, 44), df=None):
    rows = []
    runners = {
        "Linear SVM": classical.run_linear_svm,
        "MLP": classical.run_mlp,
        "RNN": classical.run_rnn,
        "Bi-RNN": classical.run_bi_rnn,
    }
    for name, runner in runners.items():
        accs, f1s, params = [], [], None
        for seed in seeds:
            split = build_split(algorithm, REF_SCALE, max_per_class=max_per_class, seed=seed, df=df)
            res = runner(split.X_train, split.y_train, split.X_test, split.y_test, seed=seed)
            if res is None:
                break
            accs.append(res["accuracy"]); f1s.append(res["f1"]); params = res["params"]
        if not accs:
            print(f"  {name:11s} skipped (dependency missing, e.g. torch)")
            continue
        rows.append({"model": name, "accuracy_mean": np.mean(accs), "accuracy_std": np.std(accs),
                     "f1_mean": np.mean(f1s), "f1_std": np.std(f1s), "params": params})
        print(f"  {name:11s} acc={np.mean(accs):.3f} f1={np.mean(f1s):.3f} params={params}")

    # VQC reference
    accs, f1s = [], []
    for seed in seeds:
        split = build_split(algorithm, REF_SCALE, max_per_class=max_per_class, seed=seed, df=df)
        m, _ = _train_eval(split, r_zz=REF_RZZ, r_ra=REF_RRA, optimizer=REF_OPT, seed=seed)
        accs.append(m["accuracy"]); f1s.append(m["f1"])
    rows.append({"model": "VQC (Proposed)", "accuracy_mean": np.mean(accs),
                 "accuracy_std": np.std(accs), "f1_mean": np.mean(f1s),
                 "f1_std": np.std(f1s), "params": _vqc_param_count()})
    print(f"  {'VQC':11s} acc={np.mean(accs):.3f} f1={np.mean(f1s):.3f} params={_vqc_param_count()}")
    return _save(pd.DataFrame(rows), f"table10_classical_{algorithm}.csv")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _qnn_predict(tr, X, sampler, *, basis_transpile=False):
    return infer_predict(tr.nn, tr.weights, X, sampler, basis_transpile=basis_transpile)


def _aggregate(label, per_seed):
    def ms(key):
        vals = [m[key] for m in per_seed]
        return float(np.mean(vals)), float(np.std(vals))
    a_m, a_s = ms("accuracy"); f_m, f_s = ms("f1")
    it_m, _ = ms("iterations"); t_m, _ = ms("time_s")
    return {"config": label, "accuracy_mean": a_m, "accuracy_std": a_s,
            "f1_mean": f_m, "f1_std": f_s, "iterations": it_m, "time_s": t_m}


def _shot_row(shots, accs, f1s):
    return {"shots": shots, "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)), "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)), "accuracy_min": float(np.min(accs)),
            "accuracy_max": float(np.max(accs)), "f1_min": float(np.min(f1s)),
            "f1_max": float(np.max(f1s))}


def _vqc_param_count():
    from .model import build_ansatz
    return build_ansatz(REF_RRA).num_parameters


# --------------------------------------------------------------------------- #
# Train the best-performing reference configuration and persist theta.
# --------------------------------------------------------------------------- #
def save_best_model(algorithm="RSA", *, max_per_class=400, seed=42, df=None,
                    filename=None):
    """Train the paper's best config (R_ZZ,R_RA)=(1,2), [0,2pi], L-BFGS-B and save theta."""
    from .persist import WEIGHTS_DIR, load_weights, save_weights

    split = build_split(algorithm, REF_SCALE, max_per_class=max_per_class, seed=seed, df=df)
    print(f"[save_best] {split.summary()}")
    tr = train_vqc(split.X_train, split.y_train, r_zz=REF_RZZ, r_ra=REF_RRA,
                   optimizer=REF_OPT, seed=seed)
    pred = predict(tr.vqc, split.X_test)
    metrics = classification_metrics(split.y_test, pred)
    print(f"  trained: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} "
          f"theta={tr.weights.tolist()}")

    fname = filename or f"best_{algorithm}_RZZ{REF_RZZ}_RRA{REF_RRA}.npz"
    path = os.path.join(WEIGHTS_DIR, fname)
    save_weights(path, weights=tr.weights, r_zz=REF_RZZ, r_ra=REF_RRA,
                 scaling_range=REF_SCALE, scaler=split.scaler, optimizer=REF_OPT,
                 algorithm=algorithm, metrics=metrics)

    # Round-trip check: reload theta and confirm identical predictions on the
    # (already-scaled) test set.
    reloaded = load_weights(path)
    rt = np.asarray(reloaded._fresh_nn().forward(split.X_test, reloaded.weights))
    rt = rt.argmax(axis=1).astype(int)
    print(f"  round-trip reload matches original: {bool((rt == pred).all())} "
          f"({int((rt == pred).sum())}/{len(pred)})")
    return path, metrics
