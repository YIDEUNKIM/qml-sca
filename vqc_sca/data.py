"""Dataset loading and preprocessing (paper Section 3.2 + Table 2).

The SCADataset (ref. [54] in the paper) is a public side-channel dataset:
    https://github.com/PLASS-Lab/SCADataset

Each row has columns:
    Sequence    - global execution order index
    Power       - measured power-consumption value
    label       - 0 = original (real) operation, 1 = inserted (dummy) operation
    instruction - executed assembly opcode
    context     - {RSA,Hash,DES}_{plaintext,password}

Paper feature construction (Section 3.2 / 4.1):
    - feature dimension d = 2  ->  (normalized sequence position, power value)
    - number of qubits n = d = 2
    - min-max scaling (Eq. 2) into a target range [a, b]
      with [a,b] in {[0,1], [0,pi], [0,2pi], [-pi,pi]}  (Eq. 3)

The paper groups the two sub-contexts of each algorithm together. Verified
against Table 2 of the paper (counts reproduce exactly):
    RSA  = RSA_plaintext + RSA_password   -> 13,697 rows (train 10,957 / test 2,740)
    Hash = Hash_plaintext + Hash_password -> 19,739 rows (train 15,791 / test 3,948)
    DES  = DES_plaintext + DES_password   -> 799,119 rows, train downsampled to 20%
The split is 80/20 stratified by label, and for DES the *training* portion is
further downsampled to 20% (paper Section 4.1) to keep VQC runtime tractable.
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Map a high-level algorithm name to the dataset sub-contexts it spans.
ALGO_CONTEXTS = {
    "RSA": ["RSA_plaintext", "RSA_password"],
    "Hash": ["Hash_plaintext", "Hash_password"],
    "DES": ["DES_plaintext", "DES_password"],
}

# Paper Eq. (3): the four min-max scaling target ranges.
SCALING_RANGES = {
    "[0,1]": (0.0, 1.0),
    "[0,pi]": (0.0, np.pi),
    "[0,2pi]": (0.0, 2.0 * np.pi),
    "[-pi,pi]": (-np.pi, np.pi),
}

_RAW_URL = "https://raw.githubusercontent.com/PLASS-Lab/SCADataset/main/SCADataset.csv"
_DEFAULT_CSV = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "SCADataset.csv"
)


def ensure_dataset(csv_path: str = _DEFAULT_CSV) -> str:
    """Return a path to SCADataset.csv, downloading it once if necessary."""
    if os.path.exists(csv_path):
        return csv_path
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    print(f"[data] downloading SCADataset.csv -> {csv_path}")
    urllib.request.urlretrieve(_RAW_URL, csv_path)
    return csv_path


def load_raw(csv_path: str = _DEFAULT_CSV) -> pd.DataFrame:
    """Load the full SCADataset CSV."""
    csv_path = ensure_dataset(csv_path)
    return pd.read_csv(csv_path)


@dataclass
class Split:
    """A prepared train/test split with scaled 2-D features."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: MinMaxScaler
    algorithm: str
    scaling_range: str

    def summary(self) -> str:
        def counts(y):
            return f"real(0)={int((y == 0).sum())} dummy(1)={int((y == 1).sum())}"

        return (
            f"{self.algorithm} | scale {self.scaling_range} | "
            f"train[{len(self.y_train)}: {counts(self.y_train)}] "
            f"test[{len(self.y_test)}: {counts(self.y_test)}]"
        )


def _subsample_per_class(X, y, max_per_class, rng):
    """Balanced cap of at most ``max_per_class`` samples per class."""
    idx = []
    for cls in (0, 1):
        cls_idx = np.where(y == cls)[0]
        if len(cls_idx) > max_per_class:
            cls_idx = rng.choice(cls_idx, size=max_per_class, replace=False)
        idx.append(cls_idx)
    idx = np.concatenate(idx)
    rng.shuffle(idx)
    return X[idx], y[idx]


def build_split(
    algorithm: str = "RSA",
    scaling_range: str = "[0,2pi]",
    *,
    test_size: float = 0.2,
    train_fraction: float = 1.0,
    des_downsample: bool = True,
    max_per_class: int | None = None,
    seed: int = 42,
    df: pd.DataFrame | None = None,
    csv_path: str = _DEFAULT_CSV,
) -> Split:
    """Build a preprocessed train/test split for one algorithm context.

    Parameters
    ----------
    algorithm        : "RSA", "Hash" or "DES".
    scaling_range    : key of SCALING_RANGES (paper Eq. 3).
    test_size        : held-out fraction (paper uses an 80/20 split).
    train_fraction   : Section 4.4 sweep -- fraction of the *training* set to keep
                       (1.0, 0.5, 0.2, 0.1), applied after the split.
    des_downsample   : Section 4.1 -- downsample the DES training set to 20%.
    max_per_class    : optional balanced cap per class (for fast/smoke runs).
                       Set to None to use the paper-scale data.
    seed             : RNG seed for the split / subsampling.
    """
    if algorithm not in ALGO_CONTEXTS:
        raise ValueError(f"unknown algorithm {algorithm!r}; choose {list(ALGO_CONTEXTS)}")
    if scaling_range not in SCALING_RANGES:
        raise ValueError(f"unknown scaling_range {scaling_range!r}; choose {list(SCALING_RANGES)}")

    if df is None:
        df = load_raw(csv_path)
    sub = df[df["context"].isin(ALGO_CONTEXTS[algorithm])]

    # 2-D feature vector: (sequence position, power value). Eq. (1), Section 4.1.
    X = sub[["Sequence", "Power"]].to_numpy(dtype=float)
    y = sub["label"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    rng = np.random.default_rng(seed)

    # DES: downsample the training portion to 20% of its size (Section 4.1).
    if algorithm == "DES" and des_downsample:
        keep = rng.choice(len(y_train), size=int(round(0.2 * len(y_train))), replace=False)
        X_train, y_train = X_train[keep], y_train[keep]

    # Section 4.4: training-data fraction sweep.
    if train_fraction < 1.0:
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=train_fraction, stratify=y_train, random_state=seed
        )

    # Optional balanced cap to keep statevector simulation fast.
    if max_per_class is not None:
        X_train, y_train = _subsample_per_class(X_train, y_train, max_per_class, rng)
        X_test, y_test = _subsample_per_class(X_test, y_test, max_per_class, rng)

    # Min-max scaling fit on the training set (Eq. 2), applied to train and test.
    lo, hi = SCALING_RANGES[scaling_range]
    scaler = MinMaxScaler(feature_range=(lo, hi)).fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    return Split(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        scaler=scaler,
        algorithm=algorithm,
        scaling_range=scaling_range,
    )
