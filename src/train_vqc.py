"""Train and evaluate a 4-qubit Variational Quantum Classifier (VQC) on reduced PCA features.

Run from project root:
    PYTHONPATH=.:src .venv/bin/python -m src.train_vqc
"""

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from qiskit import QuantumCircuit, qasm3, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import real_amplitudes, z_feature_map, zz_feature_map
from qiskit.primitives import StatevectorSampler
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.preprocess import LABELS  # noqa: E402
from src.reduce import DEFAULT_COMPONENTS, DEFAULT_METHOD, METHODS, load_reduced_features  # noqa: E402
from src import qng  # noqa: E402

def output_paths(tag: str) -> tuple[Path, Path, Path, Path]:
    """Model, report, plot and QASM paths for one setup, e.g. tag = 'pca4'."""
    return (
        PROJECT_ROOT / "models" / f"vqc_model_{tag}.joblib",
        PROJECT_ROOT / "results" / f"vqc_report_{tag}.txt",
        PROJECT_ROOT / "results" / f"vqc_results_{tag}.png",
        PROJECT_ROOT / "results" / f"vqc_circuit_{tag}.qasm",
    )



def build_ry_feature_map(n_qubits: int, reps: int = 1) -> QuantumCircuit:
    """Build Ry(x) angle encoding circuit matching src/reduce.py [0, pi] scaling."""
    x = ParameterVector("x", n_qubits)
    qc = QuantumCircuit(n_qubits, name="RyFeatureMap")
    for _ in range(reps):
        for q in range(n_qubits):
            qc.ry(x[q], q)
    return qc


# Noise used for the "noisy simulator" results, in the report and the web demo.
# Typical rates for today's hardware, not taken from one real device.
NOISE_RATES = {"p_1q": 0.005, "p_2q": 0.02, "p_readout": 0.03}
NOISY_SHOTS = 1024


def build_noise_model(p_1q: float = 0.005, p_2q: float = 0.02, p_readout: float = 0.03) -> NoiseModel:
    """Build a realistic NISQ noise model (1Q/2Q depolarizing + readout bit-flip)."""
    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(depolarizing_error(p_1q, 1), ["rx", "ry", "rz", "h", "sx", "x"])
    noise_model.add_all_qubit_quantum_error(depolarizing_error(p_2q, 2), ["cx"])
    ro_err = ReadoutError([[1 - p_readout, p_readout], [p_readout, 1 - p_readout]])
    noise_model.add_all_qubit_readout_error(ro_err)
    return noise_model


def calibrate_readout_matrix(n_qubits: int, backend: AerSimulator, shots: int = 2048) -> np.ndarray:
    """Measure per-qubit readout calibration matrices and form their tensor inverse."""
    inv_mats = []
    for _ in range(n_qubits):
        m = np.zeros((2, 2))
        for state in (0, 1):
            qc = QuantumCircuit(1, 1)
            if state == 1:
                qc.x(0)
            qc.measure(0, 0)
            counts = backend.run(qc, shots=shots).result().get_counts()
            m[0, state] = counts.get("0", 0) / shots
            m[1, state] = counts.get("1", 0) / shots
        inv_mats.append(np.linalg.inv(m))

    full_inv = inv_mats[0]
    for mat in inv_mats[1:]:
        full_inv = np.kron(full_inv, mat)
    return full_inv


class NoisyRunner:
    """
    Run a trained VQC on a noisy simulator, with and without readout error
    mitigation, measuring each recording `shots` times.

    circuit: feature map + ansatz with the trained weights already bound;
    inputs: its remaining parameters (the input angles).
    seed: fixes the simulated shot noise, so the same input gives the same
    result (None: different on every run).
    """

    def __init__(
        self,
        circuit: QuantumCircuit,
        inputs: list,
        n_classes: int,
        noise_model: NoiseModel | None = None,
        shots: int = NOISY_SHOTS,
        seed: int | None = None,
    ):
        self.backend = AerSimulator(
            noise_model=noise_model or build_noise_model(**NOISE_RATES),
            seed_simulator=seed,
        )
        measured = circuit.copy()
        measured.measure_all()
        # Transpile once; only the input angles change per recording.
        pm = generate_preset_pass_manager(optimization_level=1, backend=self.backend)
        self.circuit = pm.run(measured)
        self.inputs = inputs
        self.n_classes = n_classes
        self.n_qubits = circuit.num_qubits
        self.shots = shots
        self.inv_readout = calibrate_readout_matrix(self.n_qubits, self.backend, shots=2048)

    def _to_classes(self, probs: np.ndarray) -> np.ndarray:
        # Same rule as training: bitstring index % n_classes -> class.
        out = np.zeros(self.n_classes)
        for index, p in enumerate(probs):
            out[index % self.n_classes] += p
        return out

    def predict_proba(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Noisy and mitigated class probabilities, each (n_recordings, n_classes)."""
        X = np.atleast_2d(X)
        circuits = [
            self.circuit.assign_parameters(dict(zip(self.inputs, angles))) for angles in X
        ]
        result = self.backend.run(circuits, shots=self.shots).result()

        noisy, mitigated = [], []
        for i in range(len(X)):
            probs = np.zeros(2**self.n_qubits)
            for bitstr, count in result.get_counts(i).items():
                probs[int(bitstr.replace(" ", ""), 2)] = count / self.shots

            mit = np.clip(self.inv_readout @ probs, 0.0, None)
            if mit.sum() > 0:
                mit /= mit.sum()
            noisy.append(self._to_classes(probs))
            mitigated.append(self._to_classes(mit))
        return np.array(noisy), np.array(mitigated)


def evaluate_noisy_and_mitigated(
    vqc: VQC,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_qubits: int,
    n_classes: int,
    noise_model: NoiseModel,
    shots: int = NOISY_SHOTS,
) -> tuple[float, float]:
    """Evaluate trained VQC under noisy AerSimulator and readout error mitigation."""
    circuit = vqc.circuit.assign_parameters(dict(zip(vqc.ansatz.parameters, vqc.weights)))
    runner = NoisyRunner(circuit, list(vqc.feature_map.parameters), n_classes, noise_model, shots)
    noisy, mitigated = runner.predict_proba(X_test)
    return (
        accuracy_score(y_test, noisy.argmax(axis=1)),
        accuracy_score(y_test, mitigated.argmax(axis=1)),
    )


def build_feature_map(name: str, n_qubits: int, reps: int) -> QuantumCircuit:
    """The encoding circuit used in training: ry, z or zz."""
    if name == "ry":
        return build_ry_feature_map(n_qubits=n_qubits, reps=reps)
    if name == "z":
        return z_feature_map(feature_dimension=n_qubits, reps=reps)
    return zz_feature_map(feature_dimension=n_qubits, reps=reps)


class TrainedVQC:
    """
    A saved VQC, rebuilt for prediction (no training objects needed).

    Prediction uses exact statevector probabilities, i.e. the result of
    infinitely many shots, so it is deterministic.
    """

    def __init__(self, saved: dict):
        self.labels = saved["labels"]
        self.n_qubits = saved["n_qubits"]
        feature_map = build_feature_map(
            saved.get("feature_map", "ry"), self.n_qubits, saved["fm_reps"]
        )
        ansatz = real_amplitudes(num_qubits=self.n_qubits, reps=saved["ansatz_reps"])

        # Fix the trained weights once; only the input angles change per recording.
        self.circuit = feature_map.compose(ansatz).assign_parameters(
            dict(zip(ansatz.parameters, saved["weights"]))
        )
        self.inputs = list(feature_map.parameters)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities, shape (n_recordings, n_classes)."""
        from qiskit.quantum_info import Statevector

        n_classes = len(self.labels)
        out = np.zeros((len(X), n_classes))
        for row, angles in enumerate(np.atleast_2d(X)):
            bound = self.circuit.assign_parameters(dict(zip(self.inputs, angles)))
            probs = Statevector(bound).probabilities()
            # Same rule as training: bitstring index % n_classes -> class.
            for index, p in enumerate(probs):
                out[row, index % n_classes] += p
        return out

    def noisy_runner(self, seed: int | None = None) -> "NoisyRunner":
        """The same circuit on the noisy simulator (see NoisyRunner)."""
        return NoisyRunner(self.circuit, self.inputs, len(self.labels), seed=seed)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted labels ('yes', 'no', 'go', 'stop')."""
        return np.array(self.labels)[self.predict_proba(X).argmax(axis=1)]


def load_vqc(tag: str = f"{DEFAULT_METHOD}{DEFAULT_COMPONENTS}") -> TrainedVQC:
    """Load a VQC saved by main(), e.g. tag='lda3' -> models/vqc_model_lda3.joblib."""
    model_path = output_paths(tag)[0]
    if not model_path.is_file():
        raise FileNotFoundError(f"No model at {model_path}. Run: uv run python -m src.train_vqc")
    return TrainedVQC(joblib.load(model_path))


def predict_file(
    file_path: str | Path,
    calibration_files: list[str | Path],
    tag: str = f"{DEFAULT_METHOD}{DEFAULT_COMPONENTS}",
) -> str:
    """
    Classify one WAV file with the saved reducer + VQC.

    calibration_files: a few recordings of the same speaker, ideally each
    command about 3 times, used for speaker normalization.
    """
    from src.reduce import load_reducer, speaker_stats_from_files, transform_audio

    reducer = load_reducer()
    stats = speaker_stats_from_files(calibration_files, reducer)
    angles = transform_audio(file_path, reducer, speaker_stats=stats)
    return str(load_vqc(tag).predict(angles.reshape(1, -1))[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VQC on reduced PCA features.")
    parser.add_argument("--components", type=int, default=DEFAULT_COMPONENTS, help="Number of reduced features / qubits")
    parser.add_argument("--method", choices=METHODS, default=DEFAULT_METHOD, help=f"Feature reduction used in src.reduce (default: {DEFAULT_METHOD})")
    parser.add_argument("--optimizer", choices=qng.OPTIMIZERS, default="cobyla",
                        help="cobyla (default), qng (Quantum Natural Gradient) or gd (plain gradient descent)")
    parser.add_argument("--loss", choices=qng.LOSSES, default="cross_entropy",
                        help="cross_entropy (default) or fidelity (1 - fidelity with the true class subspace)")
    parser.add_argument("--maxiter", type=int, default=None, help="Max iterations (default: 1000 for COBYLA, 200 for qng/gd)")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate for qng/gd (default: 0.1)")
    parser.add_argument("--reg", type=float, default=0.01, help="QNG metric regularization (default: 0.01)")
    parser.add_argument("--fm-reps", type=int, default=1, help="ZZFeatureMap repetitions (default: 1)")
    parser.add_argument("--feature-map", choices=["ry", "z", "zz"], default="ry", help="Feature map type (default: ry)")
    parser.add_argument("--ansatz-reps", type=int, default=5, help="RealAmplitudes repetitions (default: 5)")
    parser.add_argument("--no-noise", action="store_true", help="Skip noisy Aer + readout mitigation evaluation")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the starting weights and the sampler (default: 0)")
    args = parser.parse_args()

    X_train, X_test, y_train_str, y_test_str = load_reduced_features(n_components=args.components, method=args.method)
    if args.maxiter is None:
        args.maxiter = 1000 if args.optimizer == "cobyla" else 200
    # The original setup (Qiskit VQC, COBYLA, cross-entropy) keeps its file
    # names (the web demo serves it); other setups get a suffix, e.g.
    # vqc_model_lda3_qng_fidelity.joblib.
    use_qiskit_vqc = args.optimizer == "cobyla" and args.loss == "cross_entropy"
    tag = f"{args.method}{args.components}"
    if not use_qiskit_vqc:
        tag += f"_{args.optimizer}_{args.loss}"
    MODEL_PATH, REPORT_PATH, PLOT_PATH, QASM_PATH = output_paths(tag)
    labels = list(LABELS)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    y_train = np.array([label_to_idx[lbl] for lbl in y_train_str])
    y_test = np.array([label_to_idx[lbl] for lbl in y_test_str])

    n_qubits = X_train.shape[1]
    n_classes = len(labels)
    print(f"Loaded {args.method.upper()}-{n_qubits} features: {len(X_train)} train / {len(X_test)} test")
    print(f"Classes: {labels}")

    if args.feature_map == "ry":
        feature_map = build_ry_feature_map(n_qubits=n_qubits, reps=args.fm_reps)
    elif args.feature_map == "z":
        feature_map = z_feature_map(feature_dimension=n_qubits, reps=args.fm_reps)
    else:
        feature_map = zz_feature_map(feature_dimension=n_qubits, reps=args.fm_reps)
    ansatz = real_amplitudes(num_qubits=n_qubits, reps=args.ansatz_reps)
    # Fixed seed: the starting weights decide a lot (the same settings have
    # scored 0.70 to 0.80 on one speaker), so runs must be repeatable.
    initial_point = np.random.default_rng(args.seed).uniform(-np.pi, np.pi, ansatz.num_parameters)
    losses: list[float] = []
    history = None
    vqc = None

    if use_qiskit_vqc:
        optimizer_name = f"COBYLA(maxiter={args.maxiter})"

        def callback(_weights, obj_val):
            losses.append(float(obj_val))
            if len(losses) % 25 == 0 or len(losses) == 1:
                print(f"  Iter {len(losses):3d} | Loss: {obj_val:.4f}")

        vqc = VQC(
            feature_map=feature_map,
            ansatz=ansatz,
            optimizer=COBYLA(maxiter=args.maxiter),
            sampler=StatevectorSampler(seed=args.seed),
            interpret=lambda x: x % n_classes,
            output_shape=n_classes,
            callback=callback,
            initial_point=initial_point,
        )
        print(f"\nTraining VQC ({n_qubits} qubits, {optimizer_name}, cross_entropy loss, seed={args.seed})...")
        vqc.fit(X_train, y_train)
        weights = vqc.weights
    else:
        # Exact statevector training: fidelity or cross-entropy loss,
        # parameter-shift gradients, QNG / GD / COBYLA (src/qng.py).
        if args.optimizer == "qng":
            optimizer_name = f"QNG(lr={args.lr}, reg={args.reg}, maxiter={args.maxiter})"
        elif args.optimizer == "gd":
            optimizer_name = f"GradientDescent(lr={args.lr}, maxiter={args.maxiter})"
        else:
            optimizer_name = f"COBYLA(maxiter={args.maxiter})"
        print(f"\nTraining VQC ({n_qubits} qubits, {optimizer_name}, {args.loss} loss, seed={args.seed})...")
        weights, history = qng.train(
            feature_map, ansatz, X_train, y_train, n_classes,
            loss=args.loss, optimizer=args.optimizer, lr=args.lr,
            maxiter=args.maxiter, reg=args.reg, initial_point=initial_point,
        )
        losses = [h["loss"] for h in history]

    saved = {
        "weights": np.asarray(weights),
        "labels": labels,
        "n_qubits": n_qubits,
        "feature_map": args.feature_map,
        "fm_reps": args.fm_reps,
        "ansatz_reps": args.ansatz_reps,
        "method": args.method,
        "seed": args.seed,
        "loss": args.loss,
        "optimizer": optimizer_name,
        "loss_history": losses,
        "history": history,
    }
    # Score with exact probabilities, as the web demo does. vqc.predict
    # samples 1024 shots, which adds noise to the "ideal" accuracy.
    trained = TrainedVQC(saved)
    train_acc = float(accuracy_score(y_train, trained.predict_proba(X_train).argmax(axis=1)))
    y_pred = trained.predict_proba(X_test).argmax(axis=1)
    test_acc = float(accuracy_score(y_test, y_pred))
    sampled_acc = float(accuracy_score(y_test, vqc.predict(X_test))) if vqc is not None else None
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    report = classification_report(y_test, y_pred, target_names=labels, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    lines = [
        f"Circuit: {args.feature_map.upper()}FeatureMap(reps={args.fm_reps}) + RealAmplitudes(reps={args.ansatz_reps}) + {optimizer_name}, seed {args.seed}",
        f"Loss: {args.loss} | iterations: {len(losses)} | final training loss: {losses[-1]:.4f}",
        "",
        "VQC evaluation (test set; exact probabilities unless noted)",
        f"Train Accuracy   : {train_acc:.4f}",
        f"Accuracy         : {test_acc:.4f}",
    ]
    if sampled_acc is not None:
        lines.append(f"Sampled Acc      : {sampled_acc:.4f}  (1024 shots, no noise)")
    lines += [
        f"Precision (macro): {prec:.4f}",
        f"Recall (macro)   : {rec:.4f}",
        f"F1-score (macro) : {f1:.4f}",
    ]

    if not args.no_noise:
        print("\nEvaluating under NISQ Noise (AerSimulator) + Readout Error Mitigation...")
        noise_model = build_noise_model(**NOISE_RATES)
        runner = NoisyRunner(trained.circuit, trained.inputs, n_classes, noise_model)
        noisy, mitigated = runner.predict_proba(X_test)
        noisy_acc = accuracy_score(y_test, noisy.argmax(axis=1))
        mit_acc = accuracy_score(y_test, mitigated.argmax(axis=1))
        lines.extend([
            f"Noisy Aer Acc    : {noisy_acc:.4f}",
            f"Mitigated Acc    : {mit_acc:.4f}",
        ])

    lines.extend([
        "",
        "Classification report:",
        report.rstrip(),
        "",
        f"Confusion matrix (rows = true, columns = predicted, order = {labels}):",
        str(cm),
    ])

    report_text = "\n".join(lines) + "\n"
    print("\n" + report_text)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(f"Saved report to: {REPORT_PATH}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(saved, MODEL_PATH)
    print(f"Saved model to:  {MODEL_PATH}")

    sample_bind = dict(zip(feature_map.parameters, X_test[0])) | dict(zip(ansatz.parameters, weights))
    bound_qc = transpile(
        feature_map.compose(ansatz).assign_parameters(sample_bind),
        basis_gates=["h", "rx", "ry", "rz", "cx"],
        optimization_level=1,
    )
    export_qc = QuantumCircuit(bound_qc.num_qubits, bound_qc.num_qubits)
    export_qc.compose(bound_qc, inplace=True)
    export_qc.measure(range(bound_qc.num_qubits), range(bound_qc.num_qubits))
    with QASM_PATH.open("w", encoding="utf-8") as f:
        qasm3.dump(export_qc, f)
    print(f"Saved QASM to:   {QASM_PATH}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(losses)
    axes[0].set_title(f"VQC Training Loss ({args.method.upper()}-{n_qubits}, {args.optimizer.upper()}, {args.loss})")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Loss")

    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=axes[1], colorbar=False)
    axes[1].set_title(f"VQC Confusion Matrix (Acc: {test_acc:.1%})")

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"Saved plot to:   {PLOT_PATH}")


if __name__ == "__main__":
    main()
