"""Finite-shot and noisy-execution inference (paper Section 3.5 + 4.6).

Per the paper, shot/noise effects are evaluated at *inference time* with the
trained parameters held fixed (Section 3.5, last paragraph). We therefore:
  1. train ideally (analytic statevector), then
  2. clone the trained SamplerQNN, swap in a finite-shot and/or noisy sampler,
     and run forward inference with the same fixed weights.

Cloning the trained network (rather than rebuilding the circuit from scratch)
preserves qiskit-machine-learning's internal circuit reparameterization, so the
shot/noise predictions track the analytic ones exactly in the high-shot limit.

Noise model: derived from an IBM backend (ibm_fez). Since reproducing the exact
calibration requires IBM Quantum access, we reconstruct an equivalent
parameterized model from the error rates the paper reports in Table 9 (the
scale = 1.0 baseline), and scale them by the noise factor:

    e_1q = 0.000310 * scale   (single-qubit gate depolarizing error)
    e_2q = 0.002631 * scale   (two-qubit gate depolarizing error)
    e_ro = 0.014465 * scale   (measurement / readout error)
"""
from __future__ import annotations

import copy

import numpy as np
from qiskit import transpile
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from qiskit_aer.primitives import SamplerV2 as AerSampler

# Baseline ibm_fez-derived error rates at noise scale = 1.0 (paper Table 9).
BASE_E1Q = 0.000310
BASE_E2Q = 0.002631
BASE_ERO = 0.014465

_ONE_Q_GATES = ["id", "rz", "sx", "x", "ry", "rx", "h", "p", "u", "u1", "u2", "u3"]
_TWO_Q_GATES = ["cx", "cz", "ecr"]

# Basis the composite feature map / ansatz are decomposed into before Aer
# simulation, and to which the noise model's gate-error lists apply.
_BASIS_GATES = ["h", "p", "ry", "rz", "rx", "sx", "x", "u", "cx"]


def make_noise_model(scale: float = 1.0):
    """Build an ibm_fez-derived noise model scaled by ``scale`` (Table 9)."""
    e1q = BASE_E1Q * scale
    e2q = BASE_E2Q * scale
    ero = BASE_ERO * scale

    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(e1q, 1), _ONE_Q_GATES)
    nm.add_all_qubit_quantum_error(depolarizing_error(e2q, 2), _TWO_Q_GATES)
    nm.add_all_qubit_readout_error(ReadoutError([[1 - ero, ero], [ero, 1 - ero]]))

    rates = {"e1q": e1q, "e2q": e2q, "ero": ero}
    return nm, rates


def _clone_with_sampler(nn, sampler, basis_transpile: bool):
    """Deep-copy a trained SamplerQNN and swap in a new sampler.

    When ``basis_transpile`` is True the internal circuit is flattened to basis
    gates first (required for Aer, which cannot execute the composite
    ZZFeatureMap / RealAmplitudes instruction blocks directly).
    """
    nn2 = copy.deepcopy(nn)
    if basis_transpile:
        nn2._circuit = transpile(nn2._circuit, basis_gates=_BASIS_GATES, optimization_level=0)
    nn2.sampler = sampler
    return nn2


def infer_proba(nn, weights, X, sampler, *, basis_transpile: bool = False) -> np.ndarray:
    """Class probabilities for X using fixed trained weights under ``sampler``."""
    nn2 = _clone_with_sampler(nn, sampler, basis_transpile)
    probs = nn2.forward(X, np.asarray(weights, dtype=float))
    return np.asarray(probs)


def infer_predict(nn, weights, X, sampler, *, basis_transpile: bool = False) -> np.ndarray:
    """Predicted labels (argmax of class probabilities) under ``sampler``."""
    probs = infer_proba(nn, weights, X, sampler, basis_transpile=basis_transpile)
    return probs.argmax(axis=1).astype(int)


def aer_noisy_sampler(shots: int, scale: float = 1.0, seed: int = 42):
    """Aer sampler with the ibm_fez-derived noise model at the given scale."""
    nm, rates = make_noise_model(scale)
    sampler = AerSampler(
        default_shots=shots,
        seed=seed,
        options={"backend_options": {"noise_model": nm}},
    )
    return sampler, rates


def aer_ideal_sampler(shots: int, seed: int = 42):
    """Aer sampler with finite shots but no noise (sanity baseline)."""
    return AerSampler(default_shots=shots, seed=seed)
