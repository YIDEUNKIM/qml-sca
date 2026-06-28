"""Compact classical baselines (paper Section 4.6.3, Table 10).

The paper compares the VQC against classical models configured with
*intentionally small* parameter counts of the same order of magnitude as the
6-parameter reference VQC:

    Linear SVM   ~ 3 params
    MLP          ~ 13 params
    RNN          ~ 13 params
    Bi-RNN       ~ 11 params

SVM and MLP use scikit-learn. The recurrent baselines (RNN / Bi-RNN) use a tiny
PyTorch model and are only run if torch is importable; otherwise they are
reported as skipped. Each 2-D sample is treated as a length-2, 1-feature
sequence for the recurrent models, matching the "time-ordered" trace view.
"""
from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

from .metrics import classification_metrics


def run_linear_svm(X_train, y_train, X_test, y_test, seed: int = 42) -> dict:
    clf = LinearSVC(C=1.0, random_state=seed, max_iter=5000)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    m = classification_metrics(y_test, pred)
    # weights (n_features) + intercept -> 2 + 1 = 3 trainable params.
    m["params"] = int(clf.coef_.size + clf.intercept_.size)
    m["model"] = "Linear SVM"
    return m


def run_mlp(X_train, y_train, X_test, y_test, seed: int = 42) -> dict:
    # 2 inputs -> 3 hidden -> 1 logit : 2*3+3 (hidden) + 3*1+1 (out) = 13 params.
    clf = MLPClassifier(
        hidden_layer_sizes=(3,),
        activation="relu",
        max_iter=2000,
        random_state=seed,
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    m = classification_metrics(y_test, pred)
    m["params"] = int(sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_))
    m["model"] = "MLP"
    return m


def _torch_rnn(X_train, y_train, X_test, y_test, bidirectional: bool, seed: int):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)

    hidden = 1  # tiny, to stay near the VQC parameter budget
    name = "Bi-RNN" if bidirectional else "RNN"

    class TinyRNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.RNN(
                input_size=1, hidden_size=hidden, batch_first=True,
                bidirectional=bidirectional, nonlinearity="tanh",
            )
            self.fc = nn.Linear(hidden * (2 if bidirectional else 1), 2)

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.fc(out[:, -1, :])

    def to_seq(X):
        # (N, 2) -> (N, seq_len=2, features=1)
        return torch.tensor(np.asarray(X), dtype=torch.float32).unsqueeze(-1)

    model = TinyRNN()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()
    Xtr, ytr = to_seq(X_train), torch.tensor(np.asarray(y_train), dtype=torch.long)

    model.train()
    for _ in range(300):
        opt.zero_grad()
        loss = loss_fn(model(Xtr), ytr)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(to_seq(X_test)).argmax(dim=1).numpy()

    m = classification_metrics(y_test, pred)
    m["params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    m["model"] = name
    return m


def run_rnn(X_train, y_train, X_test, y_test, seed: int = 42) -> dict | None:
    try:
        return _torch_rnn(X_train, y_train, X_test, y_test, bidirectional=False, seed=seed)
    except ImportError:
        return None


def run_bi_rnn(X_train, y_train, X_test, y_test, seed: int = 42) -> dict | None:
    try:
        return _torch_rnn(X_train, y_train, X_test, y_test, bidirectional=True, seed=seed)
    except ImportError:
        return None
