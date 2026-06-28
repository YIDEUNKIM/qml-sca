"""Reproduce the paper's figures from the result CSVs in results/.

    python -c "from vqc_sca import plots; plots.depth_heatmap('RSA')"   # Fig 3
    python -c "from vqc_sca import plots; plots.noise_curves('RSA')"    # Fig 5
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def _path(name):
    return os.path.join(RESULTS_DIR, name)


def depth_heatmap(algorithm="RSA"):
    """Figure 3: mean F1 over the (R_ZZ, R_RA) depth grid."""
    df = pd.read_csv(_path(f"table4_circuit_depth_{algorithm}.csv"))
    grid = df.pivot(index="R_ZZ", columns="R_RA", values="f1")
    fig, ax = plt.subplots(figsize=(4, 3))
    im = ax.imshow(grid.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(grid.columns)), grid.columns)
    ax.set_yticks(range(len(grid.index)), grid.index)
    ax.set_xlabel(r"$R_{RA}$"); ax.set_ylabel(r"$R_{ZZ}$"); ax.set_title(f"{algorithm}: F1")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid.values[i, j]:.3f}", ha="center", va="center")
    fig.colorbar(im, ax=ax, label="F1")
    out = _path(f"fig3_depth_heatmap_{algorithm}.png")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"[saved] {out}")
    return out


def noise_curves(algorithm="RSA"):
    """Figure 5: F1 vs noise scale for several shot budgets."""
    df = pd.read_csv(_path(f"table9_noise_{algorithm}.csv"))
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for shots in sorted(df["shots"].unique()):
        sub = df[df["shots"] == shots].sort_values("scale")
        ax.plot(sub["scale"], sub["f1"], marker="o", label=f"shots={shots}")
    ax.set_xlabel("Noise Scale"); ax.set_ylabel("F1"); ax.legend(fontsize=8)
    ax.set_title(f"{algorithm}: ibm_fez-derived noise sweep")
    out = _path(f"fig5_noise_{algorithm}.png")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"[saved] {out}")
    return out


def shot_curve(algorithm="RSA"):
    """Table 8: F1 vs shot budget with min-max band."""
    df = pd.read_csv(_path(f"table8_finite_shot_{algorithm}.csv"))
    df = df[df["shots"] != "Ideal"].copy()
    df["shots"] = df["shots"].astype(int)
    df = df.sort_values("shots")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(df["shots"], df["f1_mean"], marker="o")
    ax.fill_between(df["shots"], df["f1_min"], df["f1_max"], alpha=0.2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Shots"); ax.set_ylabel("F1"); ax.set_title(f"{algorithm}: finite-shot sensitivity")
    out = _path(f"fig_shots_{algorithm}.png")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"[saved] {out}")
    return out
