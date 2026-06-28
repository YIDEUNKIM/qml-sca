"""VQC model construction and training (paper Section 3.3 - 3.4).

Circuit (Eq. 6):   U(x, theta) = U_RA(theta; R_RA) . U_ZZ(x; R_ZZ)
    U_ZZ : ZZFeatureMap, full entanglement, reps = R_ZZ  (Eq. 7)
    U_RA : RealAmplitudes ansatz, full entanglement, reps = R_RA  (Eq. 8)

Output rule (Eq. 9): predicted label = argmax_c p_theta(y = c | x), where the
measured bitstrings are mapped to class probabilities by the parity
interpretation map (the qiskit-machine-learning VQC built-in mechanism).

Loss: binary cross-entropy (Section 3.4).
Optimizers compared (Section 3.4): L-BFGS-B, COBYLA, SPSA.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA, SPSA, L_BFGS_B
from qiskit_machine_learning.primitives import QMLSampler
from qiskit_machine_learning.utils import algorithm_globals

NUM_QUBITS = 2  # = feature dimension d (Section 3.2)


def build_feature_map(r_zz: int):
    """ZZFeatureMap with full entanglement and repetition depth R_ZZ (Eq. 7)."""
    return ZZFeatureMap(feature_dimension=NUM_QUBITS, reps=r_zz, entanglement="full")


def build_ansatz(r_ra: int):
    """RealAmplitudes ansatz with full entanglement and repetition depth R_RA (Eq. 8)."""
    return RealAmplitudes(num_qubits=NUM_QUBITS, reps=r_ra, entanglement="full")


def build_optimizer(name: str, maxiter: int | None = None):
    """Instantiate one of the three optimizers compared in the paper."""
    name = name.upper()
    if name in ("L-BFGS-B", "L_BFGS_B", "LBFGSB"):
        return L_BFGS_B(maxiter=maxiter or 100)
    if name == "COBYLA":
        return COBYLA(maxiter=maxiter or 100)
    if name == "SPSA":
        return SPSA(maxiter=maxiter or 300)  # paper: SPSA runs the full 300-iter budget
    raise ValueError(f"unknown optimizer {name!r}")


def exact_sampler(seed: int = 42):
    """Analytic / statevector sampler used for ideal training (Section 4.1)."""
    return QMLSampler(shots=None, seed=seed)


def finite_shot_sampler(shots: int, seed: int = 42):
    """Reference sampler in finite-shot (sampling) mode (Eq. 10)."""
    return QMLSampler(shots=shots, seed=seed)


@dataclass
class TrainResult:
    vqc: VQC
    nn: object  # the trained SamplerQNN (vqc.neural_network); reused for shot/noise inference
    weights: np.ndarray
    feature_map: object
    ansatz: object
    iterations: int
    train_time: float
    loss_history: list = field(default_factory=list)


def train_vqc(
    X_train,
    y_train,
    *,
    r_zz: int = 1,
    r_ra: int = 2,
    optimizer: str = "L-BFGS-B",
    maxiter: int | None = None,
    sampler=None,
    seed: int = 42,
) -> TrainResult:
    """Train a VQC at depth (R_ZZ, R_RA) with the given optimizer.

    The reference depth in the paper is (R_ZZ, R_RA) = (1, 2).
    """
    algorithm_globals.random_seed = seed
    feature_map = build_feature_map(r_zz)
    ansatz = build_ansatz(r_ra)
    opt = build_optimizer(optimizer, maxiter)
    if sampler is None:
        sampler = exact_sampler(seed)

    history: list[float] = []

    def callback(weights, obj_value):  # VQC callback signature
        history.append(float(obj_value))

    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=opt,
        sampler=sampler,
        callback=callback,
    )

    t0 = time.time()
    vqc.fit(X_train, y_train)
    train_time = time.time() - t0

    return TrainResult(
        vqc=vqc,
        nn=vqc.neural_network,
        weights=np.asarray(vqc.weights, dtype=float),
        feature_map=feature_map,
        ansatz=ansatz,
        iterations=len(history),  # number of objective evaluations (proxy for iterations)
        train_time=train_time,
        loss_history=history,
    )


def predict(vqc: VQC, X) -> np.ndarray:
    """Predicted class labels via the VQC output rule (Eq. 9)."""
    pred = vqc.predict(X)
    return np.asarray(pred).reshape(-1).astype(int)
