#!/usr/bin/env python3
"""Command-line driver for the VQC side-channel reproduction.

Examples
--------
    # quick smoke test (tiny subsample, runs in ~1-2 min)
    python run.py smoke

    # individual experiments (Section 4 of the paper)
    python run.py depth      --algo RSA
    python run.py optimizer  --algo RSA
    python run.py fraction   --algo RSA
    python run.py scaling    --algo RSA
    python run.py shots      --algo RSA
    python run.py noise      --algo RSA
    python run.py classical  --algo RSA

    # everything
    python run.py all --algo RSA

Use --max-per-class to control the per-class sample cap (speed vs. fidelity).
Pass --max-per-class 0 to use the full paper-scale data (slow).
"""
from __future__ import annotations

import argparse

from vqc_sca import experiments as E
from vqc_sca.data import load_raw


def _mpc(args):
    """Resolve the per-class cap (0 -> None = full data)."""
    return None if args.max_per_class == 0 else args.max_per_class


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment",
                   choices=["smoke", "depth", "optimizer", "fraction", "scaling",
                            "shots", "noise", "classical", "save-best", "all"])
    p.add_argument("--algo", default="RSA", choices=["RSA", "Hash", "DES"])
    p.add_argument("--max-per-class", type=int, default=400,
                   help="balanced per-class sample cap; 0 = full paper-scale data")
    args = p.parse_args()

    mpc = _mpc(args)
    print(f"Loading SCADataset (algo={args.algo}, max_per_class={mpc}) ...")
    df = load_raw()  # load once, reuse across experiments

    if args.experiment == "smoke":
        # Minimal end-to-end check over the core pipeline (~2-3 min).
        import vqc_sca.experiments as Ex
        split = E.build_split(args.algo, E.REF_SCALE, max_per_class=50, seed=42, df=df)
        print(f"[smoke] {split.summary()}")
        m, tr = Ex._train_eval(split, r_zz=1, r_ra=2, optimizer="L-BFGS-B", seed=42)
        print("  ideal (1,2):", {k: round(v, 3) for k, v in m.items()})
        from vqc_sca.model import finite_shot_sampler
        from vqc_sca.noise import aer_noisy_sampler
        from vqc_sca.metrics import classification_metrics
        p_shot = Ex._qnn_predict(tr, split.X_test, finite_shot_sampler(1024, seed=1000))
        print("  shots=1024:", {k: round(v, 3) for k, v in classification_metrics(split.y_test, p_shot).items()})
        samp, rates = aer_noisy_sampler(1024, scale=1.0, seed=1000)
        p_noise = Ex._qnn_predict(tr, split.X_test, samp, basis_transpile=True)
        print("  noisy 1024:", {k: round(v, 3) for k, v in classification_metrics(split.y_test, p_noise).items()})
        print("[smoke] OK")
        return

    if args.experiment in ("depth", "all"):
        E.exp_circuit_depth(args.algo, max_per_class=mpc, df=df)
    if args.experiment in ("optimizer", "all"):
        E.exp_optimizer(args.algo, max_per_class=mpc, df=df)
    if args.experiment in ("fraction", "all"):
        E.exp_train_fraction(args.algo, max_per_class=mpc, df=df)
    if args.experiment in ("scaling", "all"):
        E.exp_scaling_range(args.algo, max_per_class=mpc, df=df)
    if args.experiment in ("shots", "all"):
        E.exp_finite_shot(args.algo, max_per_class=mpc, df=df)
    if args.experiment in ("noise", "all"):
        E.exp_noise(args.algo, max_per_class=min(mpc or 300, 300), df=df)
    if args.experiment in ("classical", "all"):
        E.exp_classical(args.algo, max_per_class=mpc, df=df)
    if args.experiment in ("save-best", "all"):
        E.save_best_model(args.algo, max_per_class=mpc, df=df)


if __name__ == "__main__":
    main()
