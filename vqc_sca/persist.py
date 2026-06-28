"""Save / load trained VQC parameters (theta) and run inference from them.

A trained VQC at depth (R_ZZ, R_RA) is fully described by:
  - the trainable angles theta (RealAmplitudes parameters),
  - the circuit depths (R_ZZ, R_RA),
  - the min-max scaling used on the inputs (range + per-feature data min/max),
  - the optimizer / metrics (informational).

We persist all of this in a single ``.npz`` bundle so the model can be reloaded
and used for inference (including finite-shot / noisy evaluation) without
retraining. Reloading rebuilds a fresh VQC with the identical structure and runs
its neural network forward pass with the saved theta -- verified to reproduce
the original predictions exactly.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

from .model import build_ansatz, build_feature_map, exact_sampler
from .noise import infer_predict, infer_proba

WEIGHTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "weights"
)


def save_weights(path, *, weights, r_zz, r_ra, scaling_range, scaler,
                 optimizer="L-BFGS-B", algorithm="RSA", metrics=None):
    """Persist trained theta and everything needed to reuse the model."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(
        path,
        weights=np.asarray(weights, dtype=float),
        r_zz=int(r_zz),
        r_ra=int(r_ra),
        scaling_range=str(scaling_range),
        optimizer=str(optimizer),
        algorithm=str(algorithm),
        data_min=np.asarray(scaler.data_min_, dtype=float),
        data_max=np.asarray(scaler.data_max_, dtype=float),
        feature_min=float(scaler.feature_range[0]),
        feature_max=float(scaler.feature_range[1]),
        metrics=json.dumps(metrics or {}),
    )
    final = path if path.endswith(".npz") else path + ".npz"
    print(f"[saved] {final}  (theta dim={len(weights)})")
    return final


@dataclass
class LoadedVQC:
    """A reloaded VQC ready for inference from saved parameters."""

    weights: np.ndarray
    r_zz: int
    r_ra: int
    scaling_range: str
    optimizer: str
    algorithm: str
    data_min: np.ndarray
    data_max: np.ndarray
    feature_min: float
    feature_max: float
    metrics: dict

    def scale(self, X_raw) -> np.ndarray:
        """Apply the saved min-max scaling (Eq. 2) to raw (sequence, power) inputs."""
        X = np.asarray(X_raw, dtype=float)
        span = self.data_max - self.data_min
        span = np.where(span == 0, 1.0, span)  # avoid div-by-zero on constant features
        frac = (X - self.data_min) / span
        return self.feature_min + frac * (self.feature_max - self.feature_min)

    def _fresh_nn(self, sampler=None):
        from qiskit_machine_learning.algorithms import VQC

        vqc = VQC(
            feature_map=build_feature_map(self.r_zz),
            ansatz=build_ansatz(self.r_ra),
            sampler=sampler or exact_sampler(),
        )
        return vqc.neural_network

    def predict_proba(self, X_raw, *, sampler=None, basis_transpile=False) -> np.ndarray:
        """Class probabilities for raw inputs (optionally under a shot/noise sampler)."""
        Xs = self.scale(X_raw)
        nn = self._fresh_nn(sampler)
        if sampler is None:
            return np.asarray(nn.forward(Xs, self.weights))
        return infer_proba(nn, self.weights, Xs, sampler, basis_transpile=basis_transpile)

    def predict(self, X_raw, *, sampler=None, basis_transpile=False) -> np.ndarray:
        """Predicted labels (0 = real, 1 = dummy) for raw inputs."""
        if sampler is None:
            return self.predict_proba(X_raw).argmax(axis=1).astype(int)
        Xs = self.scale(X_raw)
        nn = self._fresh_nn(sampler)
        return infer_predict(nn, self.weights, Xs, sampler, basis_transpile=basis_transpile)


def load_weights(path) -> LoadedVQC:
    """Load a saved bundle into an inference-ready ``LoadedVQC``."""
    if not path.endswith(".npz") and not os.path.exists(path):
        path = path + ".npz"
    d = np.load(path, allow_pickle=False)
    return LoadedVQC(
        weights=d["weights"],
        r_zz=int(d["r_zz"]),
        r_ra=int(d["r_ra"]),
        scaling_range=str(d["scaling_range"]),
        optimizer=str(d["optimizer"]),
        algorithm=str(d["algorithm"]),
        data_min=d["data_min"],
        data_max=d["data_max"],
        feature_min=float(d["feature_min"]),
        feature_max=float(d["feature_max"]),
        metrics=json.loads(str(d["metrics"])),
    )
