"""Compare SVM, QSVC and VQC with leave-one-speaker-out testing.

Every model is trained once per speaker with that speaker held out, and
tested on them. Every model gets the same features and the same splits.

Run from project root:
    uv run python -m src.compare
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import (  # noqa: E402
    PRESETS,
    extract_feature_table,
    feature_names,
    normalize_by_speaker,
)
from preprocess import LABELS  # noqa: E402
from reduce import DEFAULT_COMPONENTS, DEFAULT_PRESET, SVM_LDA_PARAMS, make_reducer  # noqa: E402

REPORT_PATH = PROJECT_ROOT / "results" / "comparison.txt"

# Settings chosen with leave-one-speaker-out experiments (see report notes).
QSVC_ANGLE_MAX = np.pi / 4
QSVC_FM_REPS = 2
QSVC_C = 10
VQC_ANSATZ_REPS = 5
VQC_MAXITER = 1000


def run_svm_full(X_train, y_train, groups_train):
    """Classical SVM on all features, tuned by speaker-grouped CV."""
    from train_svm import build_model

    model = build_model(pd.Series(y_train), pd.Series(groups_train))
    model.fit(X_train, y_train, groups=groups_train)
    return model.predict


def run_svm_lda(X_train, y_train):
    """Classical SVM on the same 3 inputs the quantum models get."""
    model = Pipeline([
        ("reduce", make_reducer(DEFAULT_COMPONENTS, "lda")),
        ("svm", SVC(**SVM_LDA_PARAMS)),
    ])
    return model.fit(X_train, y_train).predict


def run_qsvc(X_train, y_train):
    """SVM with a quantum kernel: similarity = overlap of quantum states."""
    from qiskit.circuit.library import z_feature_map
    from qiskit_machine_learning.algorithms import QSVC
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel

    reducer = make_reducer(DEFAULT_COMPONENTS, "lda", angle_max=QSVC_ANGLE_MAX)
    Z_train = reducer.fit_transform(X_train, y_train)
    kernel = FidelityStatevectorKernel(
        feature_map=z_feature_map(DEFAULT_COMPONENTS, reps=QSVC_FM_REPS)
    )
    model = QSVC(quantum_kernel=kernel, C=QSVC_C).fit(Z_train, y_train)
    return lambda X: model.predict(reducer.transform(X))


def run_vqc(X_train, y_train, seed=0):
    """Variational circuit: Ry(x) encoding + trainable RealAmplitudes."""
    from qiskit.primitives import StatevectorSampler
    from qiskit.circuit.library import real_amplitudes
    from qiskit_machine_learning.algorithms import VQC
    from qiskit_machine_learning.optimizers import COBYLA
    from train_vqc import build_ry_feature_map

    reducer = make_reducer(DEFAULT_COMPONENTS, "lda")
    Z_train = reducer.fit_transform(X_train, y_train)

    labels = list(LABELS)
    y_idx = np.array([labels.index(label) for label in y_train])
    n_classes = len(labels)

    ansatz = real_amplitudes(DEFAULT_COMPONENTS, reps=VQC_ANSATZ_REPS)
    model = VQC(
        feature_map=build_ry_feature_map(DEFAULT_COMPONENTS),
        ansatz=ansatz,
        optimizer=COBYLA(maxiter=VQC_MAXITER),
        sampler=StatevectorSampler(seed=seed),
        interpret=lambda bits: bits % n_classes,
        output_shape=n_classes,
        initial_point=np.random.default_rng(seed).uniform(
            -np.pi, np.pi, ansatz.num_parameters
        ),
    )
    model.fit(Z_train, y_idx)
    return lambda X: np.array(
        [labels[int(i)] for i in np.ravel(model.predict(reducer.transform(X)))]
    )


def uncalibrated_test(raw, names, test):
    """
    Normalize the held-out speaker without their own statistics: use the
    mean of the training speakers' means and stds instead. This is what a
    new voice with no calibration recordings gets (web demo uploads).
    """
    grouped = raw[~test].groupby("speaker_id")[names]
    mean = grouped.mean().mean().to_numpy()
    std = grouped.std(ddof=0).replace(0, 1).fillna(1).mean().to_numpy()
    return (raw.loc[test, names].to_numpy() - mean) / std


def evaluate_speaker(df, raw, names, speaker, models):
    """
    Train every model with one speaker held out; return accuracies with the
    test speaker calibrated (own statistics) and uncalibrated.
    df is normalized per speaker; raw is the same table before that.
    """
    test = (df["speaker_id"] == speaker).to_numpy()
    X, y = df[names].to_numpy(), df["label"].to_numpy()
    groups = df["speaker_id"].to_numpy()
    X_train, y_train, X_test, y_test = X[~test], y[~test], X[test], y[test]
    X_test_uncal = uncalibrated_test(raw, names, test)

    runners = {
        "SVM (all features)": lambda: run_svm_full(X_train, y_train, groups[~test]),
        "SVM (3 LDA inputs)": lambda: run_svm_lda(X_train, y_train),
        "QSVC (3 qubits)": lambda: run_qsvc(X_train, y_train),
        "VQC (3 qubits)": lambda: run_vqc(X_train, y_train),
    }

    result = {"speaker": speaker, "n_test": int(test.sum())}
    for name in models:
        start = time.perf_counter()
        predict = runners[name]()          # trains the model
        train_seconds = time.perf_counter() - start

        start = time.perf_counter()
        predictions = predict(X_test)      # classifies every test recording
        infer_ms = 1000 * (time.perf_counter() - start) / len(X_test)

        result[name] = accuracy_score(y_test, predictions)
        result[f"{name} uncal"] = accuracy_score(y_test, predict(X_test_uncal))
        result[f"{name} train_s"] = train_seconds
        result[f"{name} infer_ms"] = infer_ms
        print(
            f"  {speaker}: {name:<20} acc {result[name]:.4f} "
            f"(uncalibrated {result[f'{name} uncal']:.4f}) | "
            f"train {train_seconds:.1f}s | inference {infer_ms:.2f} ms/recording",
            flush=True,
        )
    return result


def format_report(results, models, preset, n_features):
    lines = [
        "Leave-one-speaker-out comparison",
        f"Features: {preset} ({n_features}), per-speaker normalization, "
        f"shrinkage LDA -> {DEFAULT_COMPONENTS} inputs for the 3-input models",
        "",
        f"{'Model':<22}" + "".join(f"{r['speaker']:>14}" for r in results) + f"{'Mean':>10}",
        f"{'(test recordings)':<22}" + "".join(f"{r['n_test']:>14}" for r in results),
    ]
    def table(suffix):
        for name in models:
            accuracies = [r[name + suffix] for r in results]
            lines.append(
                f"{name:<22}" + "".join(f"{a:>14.4f}" for a in accuracies)
                + f"{np.mean(accuracies):>10.4f}"
            )

    header = lines[-2:]
    table("")
    lines += [
        "",
        "Without calibration (test speaker normalized with the training speakers'",
        "average statistics, as for a new voice in the web demo):",
        *header,
    ]
    table(" uncal")
    lines += [
        "",
        "Time (mean over held-out speakers; simulated on CPU, one process per speaker):",
        f"{'Model':<22}{'Train (s)':>12}{'Inference (ms/recording)':>28}",
    ]
    for name in models:
        lines.append(
            f"{name:<22}{np.mean([r[f'{name} train_s'] for r in results]):>12.1f}"
            f"{np.mean([r[f'{name} infer_ms'] for r in results]):>28.3f}"
        )
    lines += [
        "  Inference time excludes audio loading and MFCC extraction (same for all models).",
        "",
        "Settings:",
        f"  SVM (all features): StandardScaler + SVC, tuned by speaker-grouped CV",
        f"  SVM (3 LDA inputs): SVC {SVM_LDA_PARAMS}",
        f"  QSVC: ZFeatureMap(reps={QSVC_FM_REPS}), angles in [0, pi/4], C={QSVC_C}, statevector kernel",
        f"  VQC: Ry encoding + RealAmplitudes(reps={VQC_ANSATZ_REPS}), COBYLA(maxiter={VQC_MAXITER}), statevector",
        "",
        "Notes:",
        "  - Each column trains on the other speakers and tests on that speaker only.",
        "  - Calibrated: the test speaker is normalized with their own mean and std",
        "    over all their recordings (no labels used).",
        f"  - The fixed settings above were chosen by trying several options on these",
        f"    same {len(results)} speakers, so all scores are slightly optimistic. With few test",
        f"    recordings ({min(r['n_test'] for r in results)} for the smallest speaker), "
        "differences of a few points are noise.",
    ]
    return "\n".join(lines) + "\n"


def main():
    all_models = ["SVM (all features)", "SVM (3 LDA inputs)", "QSVC (3 qubits)", "VQC (3 qubits)"]
    parser = argparse.ArgumentParser(description="Leave-one-speaker-out model comparison.")
    parser.add_argument("--preset", choices=sorted(PRESETS), default=DEFAULT_PRESET)
    parser.add_argument("--skip-vqc", action="store_true", help="Skip the slow VQC (minutes per speaker).")
    args = parser.parse_args()
    models = [m for m in all_models if not (args.skip_vqc and m.startswith("VQC"))]

    names = feature_names(PRESETS[args.preset])
    print(f"Extracting '{args.preset}' features ({len(names)} per recording)...")
    raw = extract_feature_table(PRESETS[args.preset], verbose=False, drop_duplicates=True)
    df = normalize_by_speaker(raw, names)
    speakers = sorted(df["speaker_id"].unique())
    if len(speakers) < 2:
        raise RuntimeError("Need at least 2 speakers for leave-one-speaker-out.")
    print(f"{len(df)} recordings, speakers: {speakers}\n")

    # One process per held-out speaker, in parallel.
    results = Parallel(n_jobs=len(speakers))(
        delayed(evaluate_speaker)(df, raw, names, speaker, models) for speaker in speakers
    )

    report = format_report(results, models, args.preset, len(names))
    print("\n" + report)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Saved report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
