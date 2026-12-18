"""Benchmark multiple VQC configurations (PCA 3/4/6/8 and LDA-3) on the shared split.

Run from project root:
    PYTHONPATH=.:src .venv/bin/python -m src.benchmark_vqc
"""

import sys
import time
from pathlib import Path

import joblib
import numpy as np
from qiskit import QuantumCircuit, qasm3, transpile
from qiskit.circuit.library import real_amplitudes
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.preprocess import LABELS  # noqa: E402
from src.reduce import load_reduced_features  # noqa: E402
from src.train_vqc import (  # noqa: E402
    build_noise_model,
    build_ry_feature_map,
    evaluate_noisy_and_mitigated,
    output_paths,
)

CONFIGS = [
    {"name": "PCA-3 (reps=3)", "tag": "pca3", "method": "pca", "components": 3, "ansatz_reps": 3, "maxiter": 500},
    {"name": "PCA-4 (reps=3)", "tag": "pca4", "method": "pca", "components": 4, "ansatz_reps": 3, "maxiter": 500},
    {"name": "PCA-6 (reps=3)", "tag": "pca6", "method": "pca", "components": 6, "ansatz_reps": 3, "maxiter": 500},
    {"name": "PCA-8 (reps=2)", "tag": "pca8", "method": "pca", "components": 8, "ansatz_reps": 2, "maxiter": 100},
    {"name": "LDA-3 (reps=3)", "tag": "lda3_r3", "method": "lda", "components": 3, "ansatz_reps": 3, "maxiter": 500},
    {"name": "LDA-3 (reps=5)", "tag": "lda3", "method": "lda", "components": 3, "ansatz_reps": 5, "maxiter": 1000},
]


def compute_test_probabilities(
    feature_map: QuantumCircuit,
    ansatz: QuantumCircuit,
    weights: np.ndarray,
    X: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Compute deterministic statevector class probabilities for confidence scoring."""
    bound_ansatz = feature_map.compose(ansatz).assign_parameters(dict(zip(ansatz.parameters, weights)))
    inputs = list(feature_map.parameters)
    probs_out = np.zeros((len(X), n_classes))
    for row, angles in enumerate(np.atleast_2d(X)):
        sv = Statevector(bound_ansatz.assign_parameters(dict(zip(inputs, angles))))
        for idx, p in enumerate(sv.probabilities()):
            probs_out[row, idx % n_classes] += p
    return probs_out



def load_cached_result(cfg: dict) -> dict | None:
    report_path = output_paths(cfg["tag"])[1]
    if not report_path.is_file():
        return None
    content = report_path.read_text(encoding="utf-8")
    if "Mean Confidence" not in content:
        return None
    vals = {}
    for line in content.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            vals[k.strip()] = v.strip()
    try:
        return {
            "name": cfg["name"],
            "qubits": cfg["components"],
            "params": cfg["components"] * (cfg["ansatz_reps"] + 1),
            "train_acc": float(vals["Train Accuracy"]),
            "test_acc": float(vals["Accuracy"]),
            "precision": float(vals["Precision (macro)"]),
            "recall": float(vals["Recall (macro)"]),
            "f1": float(vals["F1-score (macro)"]),
            "mean_conf": float(vals["Mean Confidence"]),
            "correct_conf": float(vals["Correct Conf"]),
            "noisy_acc": float(vals["Noisy Aer Acc"]),
            "mit_acc": float(vals["Mitigated Acc"]),
            "final_loss": 0.0,
            "train_sec": float(vals["Train Time (s)"]),
        }
    except (KeyError, ValueError):
        return None


def run_one(cfg: dict, noise_model) -> dict:
    X_train, X_test, y_train_str, y_test_str = load_reduced_features(
        n_components=cfg["components"], method=cfg["method"]
    )
    labels = list(LABELS)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    y_train = np.array([label_to_idx[lbl] for lbl in y_train_str])
    y_test = np.array([label_to_idx[lbl] for lbl in y_test_str])

    n_qubits = X_train.shape[1]
    n_classes = len(labels)

    feature_map = build_ry_feature_map(n_qubits=n_qubits, reps=1)
    ansatz = real_amplitudes(num_qubits=n_qubits, reps=cfg["ansatz_reps"])
    optimizer = COBYLA(maxiter=cfg["maxiter"])
    sampler = StatevectorSampler()

    losses: list[float] = []

    def callback(_weights, obj_val):
        losses.append(float(obj_val))

    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        sampler=sampler,
        interpret=lambda x: x % n_classes,
        output_shape=n_classes,
        callback=callback,
    )

    print(f"\n=== Training {cfg['name']} ({n_qubits} qubits, maxiter={cfg['maxiter']}) ===")
    t0 = time.perf_counter()
    vqc.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0

    train_acc = float(vqc.score(X_train, y_train))
    probs = compute_test_probabilities(feature_map, ansatz, vqc.weights, X_test, n_classes)
    y_pred = probs.argmax(axis=1)
    confidences = probs.max(axis=1)

    test_acc = float(accuracy_score(y_test, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    mean_conf = float(confidences.mean())
    correct_mask = y_pred == y_test
    correct_conf = float(confidences[correct_mask].mean()) if correct_mask.any() else 0.0

    noisy_acc, mit_acc = evaluate_noisy_and_mitigated(
        vqc, X_test, y_test, n_qubits, n_classes, noise_model
    )

    MODEL_PATH, REPORT_PATH, _, QASM_PATH = output_paths(cfg["tag"])
    report = classification_report(y_test, y_pred, target_names=labels, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    lines = [
        f"Circuit: RYFeatureMap(reps=1) + RealAmplitudes(reps={cfg['ansatz_reps']}) + COBYLA(maxiter={cfg['maxiter']})",
        "",
        "VQC evaluation (test set)",
        f"Train Accuracy   : {train_acc:.4f}",
        f"Accuracy         : {test_acc:.4f}",
        f"Precision (macro): {prec:.4f}",
        f"Recall (macro)   : {rec:.4f}",
        f"F1-score (macro) : {f1:.4f}",
        f"Mean Confidence  : {mean_conf:.4f}",
        f"Correct Conf     : {correct_conf:.4f}",
        f"Noisy Aer Acc    : {noisy_acc:.4f}",
        f"Mitigated Acc    : {mit_acc:.4f}",
        f"Train Time (s)   : {train_sec:.1f}",
        "",
        "Classification report:",
        report.rstrip(),
        "",
        f"Confusion matrix (rows = true, columns = predicted, order = {labels}):",
        str(cm),
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "weights": vqc.weights,
            "labels": labels,
            "n_qubits": n_qubits,
            "feature_map": "ry",
            "fm_reps": 1,
            "ansatz_reps": cfg["ansatz_reps"],
            "method": cfg["method"],
            "loss_history": losses,
        },
        MODEL_PATH,
    )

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

    result = {
        "name": cfg["name"],
        "qubits": n_qubits,
        "params": n_qubits * (cfg["ansatz_reps"] + 1),
        "train_acc": train_acc,
        "test_acc": test_acc,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "mean_conf": mean_conf,
        "correct_conf": correct_conf,
        "noisy_acc": float(noisy_acc),
        "mit_acc": float(mit_acc),
        "final_loss": float(losses[-1]) if losses else 0.0,
        "train_sec": train_sec,
    }
    print(
        f"  Done in {train_sec:.1f}s | Train={train_acc:.2%} | Test={test_acc:.2%} "
        f"| F1={f1:.4f} | Conf={mean_conf:.2%} | Noisy={noisy_acc:.2%}"
    )
    return result


def main() -> None:
    noise_model = build_noise_model(p_1q=0.005, p_2q=0.02, p_readout=0.03)
    results = []
    for cfg in CONFIGS:
        cached = load_cached_result(cfg)
        if cached is not None:
            print(f"Skipping {cfg['name']} (using cached report)")
            results.append(cached)
        else:
            results.append(run_one(cfg, noise_model))

    header = (
        "| Model | Qubits | Params | Train Acc | Test Acc | Precision | Recall | F1-Score | Mean Conf | Correct Conf | Noisy Aer | Mitigated | Time (s) |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = []
    for r in results:
        rows.append(
            f"| {r['name']} | {r['qubits']} | {r['params']} | "
            f"{r['train_acc']:.2%} | {r['test_acc']:.2%} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['f1']:.4f} | {r['mean_conf']:.2%} | "
            f"{r['correct_conf']:.2%} | {r['noisy_acc']:.2%} | {r['mit_acc']:.2%} | {r['train_sec']:.1f} |"
        )
    table_md = header + "\n" + "\n".join(rows)

    report_md = f"""# VQC Multi-Model Benchmark Report

**Dataset:** `school-project/khmer-voice-commands` (475 recordings, 4 classes: `yes`, `no`, `go`, `stop`)  
**Features:** `deltas` (52 MFCC + delta features) with per-speaker normalization  
**Split:** Speaker-independent (`425` train: `speaker_001`, `speaker_003` | `50` test: `speaker_004`)  
**Note on LDA:** Standard LDA has a mathematical rank limit of $\\text{{n\\_classes}} - 1 = 3$ components (`LD1, LD2, LD3`). Therefore, `LDA-4/5/6` is not mathematically defined for a 4-class problem; instead, we compare `LDA-3` (`reps=3` and `reps=5`) against `PCA-3`, `PCA-4`, `PCA-6`, and `PCA-8`.

## Comparison Table

{table_md}
"""
    out_md = PROJECT_ROOT / "results" / "vqc_benchmark_report.md"
    out_md.write_text(report_md, encoding="utf-8")
    print("\n" + table_md)
    print(f"\nSaved benchmark report to: {out_md}")


if __name__ == "__main__":
    main()
