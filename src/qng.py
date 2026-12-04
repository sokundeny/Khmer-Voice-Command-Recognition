"""
Fidelity-based loss + Quantum Natural Gradient (QNG) training for the VQC.

Model
-----
A recording's 3 LDA values x are encoded with Ry(x) rotations, then the
trainable ansatz U(theta) (RealAmplitudes) acts on them:

    |psi(x, theta)> = U(theta) |phi(x)>

Class c owns the basis states whose index mod 4 == c (the same readout rule
as the Qiskit VQC and the saved models), with projector Pi_c onto them.

Fidelity-based loss
-------------------
The fidelity between the circuit's state and the target subspace of the
true class y is

    F(x, y, theta) = <psi(x, theta)| Pi_y |psi(x, theta)>      (0 <= F <= 1)

i.e. the probability of measuring a bitstring of class y. The loss is the
average infidelity over the training set:

    L(theta) = 1/N * sum_n [1 - F(x_n, y_n, theta)]

F = 1 means the state lies entirely in the correct class subspace. Unlike
cross-entropy (-log F), the infidelity is bounded in [0, 1], so a few hard
recordings cannot dominate the loss.

Gradient: parameter-shift rule
------------------------------
Every weight sits in one Ry gate, so the exact derivative of any
expectation value is

    dF/dtheta_k = [F(theta + pi/2 e_k) - F(theta - pi/2 e_k)] / 2

the same rule used on real quantum hardware (2 circuit runs per weight).

Quantum Natural Gradient
------------------------
Plain gradient descent takes equal steps in parameter space, but equal
changes of theta do not change the quantum state equally. QNG (Stokes et
al., 2020) measures step size in state space with the Fubini-Study metric

    g_ij = Re[<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>] = QFI_ij / 4

and updates

    theta <- theta - lr * (g + reg I)^-1 grad L

For an Ry gate, |d_k psi> = 1/2 |psi(theta + pi e_k)>, so g is exact. It is
averaged over the training inputs (the state depends on x). reg keeps g
invertible: some directions are nearly flat. check() verifies g against
Qiskit's QFI and the gradient against finite differences.

Speed: U(theta) is an 8x8 matrix for 3 qubits, so it is built once per
parameter setting and applied to all encoded inputs at once.
"""

from __future__ import annotations

import time

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from scipy.optimize import minimize

LOSSES = ("fidelity", "cross_entropy")
OPTIMIZERS = ("qng", "gd", "cobyla")
EPS = 1e-10


class StatevectorModel:
    """Exact simulation of feature map + ansatz on many inputs at once."""

    def __init__(self, feature_map: QuantumCircuit, ansatz: QuantumCircuit, n_classes: int):
        self.feature_map = feature_map
        self.ansatz = ansatz
        self.params = list(ansatz.parameters)
        self.n_params = len(self.params)
        self.n_classes = n_classes
        dim = 2 ** ansatz.num_qubits
        # mask[i, c] = 1 if basis state i belongs to class c (i mod n_classes).
        self.mask = np.zeros((dim, n_classes))
        self.mask[np.arange(dim), np.arange(dim) % n_classes] = 1.0

    def encode(self, X: np.ndarray) -> np.ndarray:
        """|phi(x)> for every input, shape (N, dim)."""
        fm_params = list(self.feature_map.parameters)
        return np.array([
            Statevector(self.feature_map.assign_parameters(dict(zip(fm_params, x)))).data
            for x in np.atleast_2d(X)
        ])

    def unitary(self, theta: np.ndarray) -> np.ndarray:
        return Operator(self.ansatz.assign_parameters(dict(zip(self.params, theta)))).data

    def states(self, encoded: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """|psi(x, theta)> for every encoded input, shape (N, dim)."""
        return encoded @ self.unitary(theta).T

    def class_probs(self, encoded: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """<psi|Pi_c|psi> for every input and class, shape (N, n_classes)."""
        return (np.abs(self.states(encoded, theta)) ** 2) @ self.mask


def loss_value(probs: np.ndarray, y: np.ndarray, loss: str) -> float:
    fid = probs[np.arange(len(y)), y]
    if loss == "fidelity":
        return float(np.mean(1.0 - fid))
    return float(np.mean(-np.log(fid + EPS)))


def loss_and_grad(model, encoded, y, theta, loss):
    """Loss and its exact gradient via the parameter-shift rule."""
    probs = model.class_probs(encoded, theta)
    fid = probs[np.arange(len(y)), y]
    grad = np.zeros(model.n_params)
    for k in range(model.n_params):
        shift = np.zeros(model.n_params)
        shift[k] = np.pi / 2
        f_plus = model.class_probs(encoded, theta + shift)[np.arange(len(y)), y]
        f_minus = model.class_probs(encoded, theta - shift)[np.arange(len(y)), y]
        dfid = (f_plus - f_minus) / 2
        if loss == "fidelity":
            grad[k] = -np.mean(dfid)
        else:
            grad[k] = -np.mean(dfid / (fid + EPS))
    return loss_value(probs, y, loss), grad, probs


def fubini_study_metric(model, encoded, theta) -> np.ndarray:
    """Exact Fubini-Study metric g = QFI / 4, averaged over the inputs."""
    psi = model.states(encoded, theta)                       # (N, d)
    dpsi = np.stack([                                        # (P, N, d)
        0.5 * model.states(encoded, theta + np.pi * np.eye(model.n_params)[k])
        for k in range(model.n_params)
    ])
    overlaps = np.einsum("knd,lnd->nkl", dpsi.conj(), dpsi)   # <d_k psi|d_l psi>
    berry = np.einsum("knd,nd->nk", dpsi.conj(), psi)         # <d_k psi|psi>
    g = overlaps - berry[:, :, None] * berry[:, None, :].conj()
    return np.real(g).mean(axis=0)


def train(
    feature_map: QuantumCircuit,
    ansatz: QuantumCircuit,
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    loss: str = "fidelity",
    optimizer: str = "qng",
    lr: float = 0.1,
    maxiter: int = 200,
    reg: float = 0.01,
    tol: float = 1e-5,
    initial_point: np.ndarray | None = None,
    seed: int = 0,
    verbose: bool = True,
) -> tuple[np.ndarray, list[dict]]:
    """
    Train the ansatz weights. Returns (weights, history), one history entry
    per step with loss, gradient norms and seconds.

    optimizer: qng    Quantum Natural Gradient (metric-preconditioned)
               gd     plain gradient descent (same gradient, no metric)
               cobyla gradient-free, for comparison
    """
    if loss not in LOSSES or optimizer not in OPTIMIZERS:
        raise ValueError(f"loss must be in {LOSSES}, optimizer in {OPTIMIZERS}")

    model = StatevectorModel(feature_map, ansatz, n_classes)
    encoded = model.encode(X)
    y = np.asarray(y)
    theta = (
        np.array(initial_point, dtype=float) if initial_point is not None
        else np.random.default_rng(seed).uniform(-np.pi, np.pi, model.n_params)
    )
    history: list[dict] = []

    def log(step, value, probs, start, **extra):
        entry = {
            "step": step,
            "loss": value,
            "train_acc": float((probs.argmax(axis=1) == y).mean()),
            "mean_fidelity": float(probs[np.arange(len(y)), y].mean()),
            "seconds": time.perf_counter() - start,
            **extra,
        }
        history.append(entry)
        if verbose and (step == 1 or step % 10 == 0):
            more = "".join(f" | {k} {v:.4f}" for k, v in extra.items())
            print(f"  step {step:4d} | {loss} loss {value:.4f} | train acc "
                  f"{entry['train_acc']:.3f}{more} | {entry['seconds']:.2f}s", flush=True)

    if optimizer == "cobyla":
        counter = {"n": 0}

        def fun(t):
            start = time.perf_counter()
            probs = model.class_probs(encoded, t)
            value = loss_value(probs, y, loss)
            counter["n"] += 1
            log(counter["n"], value, probs, start)
            return value

        result = minimize(fun, theta, method="COBYLA", options={"maxiter": maxiter})
        return result.x, history

    for step in range(1, maxiter + 1):
        start = time.perf_counter()
        value, grad, probs = loss_and_grad(model, encoded, y, theta, loss)
        if optimizer == "qng":
            g = fubini_study_metric(model, encoded, theta)
            # Natural gradient: solve (g + reg I) d = grad rather than invert g.
            direction = np.linalg.solve(g + reg * np.eye(model.n_params), grad)
        else:
            direction = grad
        theta = theta - lr * direction
        log(step, value, probs, start,
            grad_norm=float(np.linalg.norm(grad)),
            step_norm=float(np.linalg.norm(lr * direction)))

        if len(history) > 10 and abs(history[-11]["loss"] - history[-1]["loss"]) < tol:
            if verbose:
                print(f"  Converged at step {step} (loss change < {tol} over 10 steps).")
            break

    return theta, history


def check(n_samples: int = 6, seed: int = 0) -> None:
    """Verify the metric against Qiskit's QFI and the gradient against finite differences."""
    from qiskit.circuit.library import real_amplitudes
    from qiskit.primitives import StatevectorEstimator
    from qiskit_machine_learning.gradients import QFI, LinCombQGT

    from src.train_vqc import build_ry_feature_map

    rng = np.random.default_rng(seed)
    fm, an = build_ry_feature_map(3), real_amplitudes(3, reps=5)
    model = StatevectorModel(fm, an, 4)
    X = rng.uniform(0, np.pi, (n_samples, 3))
    y = rng.integers(0, 4, n_samples)
    theta = rng.uniform(-np.pi, np.pi, model.n_params)
    encoded = model.encode(X)

    # Metric vs Qiskit QFI / 4.
    g = fubini_study_metric(model, encoded, theta)
    circuit = fm.compose(an)
    circuits = [circuit.assign_parameters(dict(zip(fm.parameters, x))) for x in X]
    order = list(circuits[0].parameters)
    values = [theta[[model.params.index(p) for p in order]]] * n_samples
    qfis = QFI(LinCombQGT(StatevectorEstimator())).run(circuits, values, [order] * n_samples).result().qfis
    idx = [order.index(p) for p in model.params]
    g_qiskit = (np.mean(qfis, axis=0) / 4)[np.ix_(idx, idx)]
    print(f"metric vs Qiskit QFI/4: max abs diff {np.abs(g - g_qiskit).max():.2e}")

    # Parameter-shift gradient vs central finite differences.
    for loss in LOSSES:
        _, grad, _ = loss_and_grad(model, encoded, y, theta, loss)
        h, fd = 1e-5, np.zeros_like(theta)
        for k in range(len(theta)):
            e = np.zeros_like(theta); e[k] = h
            fd[k] = (loss_value(model.class_probs(encoded, theta + e), y, loss)
                     - loss_value(model.class_probs(encoded, theta - e), y, loss)) / (2 * h)
        print(f"{loss} gradient vs finite differences: max abs diff {np.abs(grad - fd).max():.2e}")


if __name__ == "__main__":
    check()
