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
from src.reduce import DEFAULT_COMPONENTS, load_reduced_features  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "vqc_model.joblib"
REPORT_PATH = PROJECT_ROOT / "results" / "vqc_report.txt"
PLOT_PATH = PROJECT_ROOT / "results" / "vqc_results.png"
QASM_PATH = PROJECT_ROOT / "results" / "vqc_circuit.qasm"



def build_ry_feature_map(n_qubits: int, reps: int = 1) -> QuantumCircuit:
    """Build Ry(x) angle encoding circuit matching src/reduce.py [0, pi] scaling."""
    x = ParameterVector("x", n_qubits)
    qc = QuantumCircuit(n_qubits, name="RyFeatureMap")
    for _ in range(reps):
        for q in range(n_qubits):
            qc.ry(x[q], q)
    return qc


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


def evaluate_noisy_and_mitigated(
    vqc: VQC,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_qubits: int,
    n_classes: int,
    noise_model: NoiseModel,
    shots: int = 1024,
) -> tuple[float, float]:
    """Evaluate trained VQC under noisy AerSimulator and readout error mitigation."""
    backend = AerSimulator(noise_model=noise_model)
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)

    base_circuit = vqc.circuit.copy()
    base_circuit.measure_all()

    inv_ro = calibrate_readout_matrix(n_qubits, backend, shots=2048)
    weights = vqc.weights
    feature_params = list(vqc.feature_map.parameters)
    weight_params = list(vqc.ansatz.parameters)

    noisy_preds, mit_preds = [], []
    for sample in X_test:
        bind_dict = dict(zip(feature_params, sample)) | dict(zip(weight_params, weights))
        bound_qc = pm.run(base_circuit.assign_parameters(bind_dict))
        counts = backend.run(bound_qc, shots=shots).result().get_counts()

        probs = np.zeros(2**n_qubits)
        for bitstr, cnt in counts.items():
            probs[int(bitstr.replace(" ", ""), 2)] = cnt / shots

        noisy_cls = np.zeros(n_classes)
        for idx, p in enumerate(probs):
            noisy_cls[idx % n_classes] += p
        noisy_preds.append(int(np.argmax(noisy_cls)))

        mit_probs = np.clip(inv_ro @ probs, 0.0, None)
        if mit_probs.sum() > 0:
            mit_probs /= mit_probs.sum()
        mit_cls = np.zeros(n_classes)
        for idx, p in enumerate(mit_probs):
            mit_cls[idx % n_classes] += p
        mit_preds.append(int(np.argmax(mit_cls)))

    return accuracy_score(y_test, noisy_preds), accuracy_score(y_test, mit_preds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VQC on reduced PCA features.")
    parser.add_argument("--components", type=int, default=DEFAULT_COMPONENTS, help="Number of PCA features / qubits")
    parser.add_argument("--maxiter", type=int, default=250, help="COBYLA max iterations (default: 250)")
    parser.add_argument("--fm-reps", type=int, default=1, help="ZZFeatureMap repetitions (default: 1)")
    parser.add_argument("--feature-map", choices=["ry", "z", "zz"], default="ry", help="Feature map type (default: ry)")
    parser.add_argument("--ansatz-reps", type=int, default=3, help="RealAmplitudes repetitions (default: 3)")
    parser.add_argument("--no-noise", action="store_true", help="Skip noisy Aer + readout mitigation evaluation")
    args = parser.parse_args()

    X_train, X_test, y_train_str, y_test_str = load_reduced_features(n_components=args.components)
    labels = list(LABELS)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    y_train = np.array([label_to_idx[lbl] for lbl in y_train_str])
    y_test = np.array([label_to_idx[lbl] for lbl in y_test_str])

    n_qubits = X_train.shape[1]
    n_classes = len(labels)
    print(f"Loaded PCA-{n_qubits} features: {len(X_train)} train / {len(X_test)} test")
    print(f"Classes: {labels}")

    if args.feature_map == "ry":
        feature_map = build_ry_feature_map(n_qubits=n_qubits, reps=args.fm_reps)
    elif args.feature_map == "z":
        feature_map = z_feature_map(feature_dimension=n_qubits, reps=args.fm_reps)
    else:
        feature_map = zz_feature_map(feature_dimension=n_qubits, reps=args.fm_reps)
    ansatz = real_amplitudes(num_qubits=n_qubits, reps=args.ansatz_reps)
    optimizer = COBYLA(maxiter=args.maxiter)
    sampler = StatevectorSampler()

    losses: list[float] = []

    def callback(_weights, obj_val):
        losses.append(float(obj_val))
        if len(losses) % 25 == 0 or len(losses) == 1:
            print(f"  Iter {len(losses):3d} | Loss: {obj_val:.4f}")

    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        sampler=sampler,
        interpret=lambda x: x % n_classes,
        output_shape=n_classes,
        callback=callback,
    )

    print(f"\nTraining VQC ({n_qubits} qubits, maxiter={args.maxiter})...")
    vqc.fit(X_train, y_train)

    train_acc = float(vqc.score(X_train, y_train))
    y_pred = vqc.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    report = classification_report(y_test, y_pred, target_names=labels, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    lines = [
        f"Circuit: {args.feature_map.upper()}FeatureMap(reps={args.fm_reps}) + RealAmplitudes(reps={args.ansatz_reps}) + COBYLA(maxiter={args.maxiter})",
        "",
        "VQC evaluation (test set)",
        f"Train Accuracy   : {train_acc:.4f}",
        f"Accuracy         : {test_acc:.4f}",
        f"Precision (macro): {prec:.4f}",
        f"Recall (macro)   : {rec:.4f}",
        f"F1-score (macro) : {f1:.4f}",
    ]

    if not args.no_noise:
        print("\nEvaluating under NISQ Noise (AerSimulator) + Readout Error Mitigation...")
        noise_model = build_noise_model(p_1q=0.005, p_2q=0.02, p_readout=0.03)
        noisy_acc, mit_acc = evaluate_noisy_and_mitigated(
            vqc, X_test, y_test, n_qubits, n_classes, noise_model
        )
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
    joblib.dump(
        {
            "weights": vqc.weights,
            "labels": labels,
            "n_qubits": n_qubits,
            "fm_reps": args.fm_reps,
            "ansatz_reps": args.ansatz_reps,
            "loss_history": losses,
        },
        MODEL_PATH,
    )
    print(f"Saved model to:  {MODEL_PATH}")

    sample_bind = dict(zip(feature_map.parameters, X_test[0])) | dict(zip(ansatz.parameters, vqc.weights))
    bound_qc = transpile(
        vqc.circuit.assign_parameters(sample_bind),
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
    axes[0].set_title(f"VQC Training Loss (PCA-{n_qubits})")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Loss")

    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=axes[1], colorbar=False)
    axes[1].set_title(f"VQC Confusion Matrix (Acc: {test_acc:.1%})")

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"Saved plot to:   {PLOT_PATH}")


if __name__ == "__main__":
    main()
