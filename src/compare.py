"""Compare SVM and VQC with leave-one-speaker-out testing.

Every model is trained once per speaker with that speaker held out, and
tested on them. Every model gets the same features and the same splits.

Run from project root (the VQC trains once per seed: --seeds 0 1 2):
    uv run python -m src.compare
"""

import argparse
import os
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
VQC_ANSATZ_REPS = 5
VQC_MAXITER = 1000
# Fidelity loss + Quantum Natural Gradient (src/qng.py).
QNG_LR = 0.1
QNG_MAXITER = 200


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

    # Predict with exact probabilities (model.predict samples 1024 shots).
    from train_vqc import TrainedVQC

    trained = TrainedVQC({
        "weights": model.weights,
        "labels": labels,
        "n_qubits": DEFAULT_COMPONENTS,
        "feature_map": "ry",
        "fm_reps": 1,
        "ansatz_reps": VQC_ANSATZ_REPS,
    })
    return lambda X: trained.predict(reducer.transform(X))


def run_vqc_qng(X_train, y_train, seed=0):
    """Same circuit as run_vqc, trained with fidelity loss + Quantum Natural Gradient."""
    from qiskit.circuit.library import real_amplitudes
    from train_vqc import TrainedVQC, build_ry_feature_map
    from src import qng

    reducer = make_reducer(DEFAULT_COMPONENTS, "lda")
    Z_train = reducer.fit_transform(X_train, y_train)
    labels = list(LABELS)
    y_idx = np.array([labels.index(label) for label in y_train])

    ansatz = real_amplitudes(DEFAULT_COMPONENTS, reps=VQC_ANSATZ_REPS)
    weights, _ = qng.train(
        build_ry_feature_map(DEFAULT_COMPONENTS), ansatz, Z_train, y_idx, len(labels),
        loss="fidelity", optimizer="qng", lr=QNG_LR, maxiter=QNG_MAXITER,
        initial_point=np.random.default_rng(seed).uniform(-np.pi, np.pi, ansatz.num_parameters),
        verbose=False,
    )
    trained = TrainedVQC({
        "weights": weights,
        "labels": labels,
        "n_qubits": DEFAULT_COMPONENTS,
        "feature_map": "ry",
        "fm_reps": 1,
        "ansatz_reps": VQC_ANSATZ_REPS,
    })
    return lambda X: trained.predict(reducer.transform(X))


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


VQC = "VQC (3 qubits)"
VQC_QNG = "VQC QNG + fidelity"
QUANTUM = (VQC, VQC_QNG)


def evaluate(df, raw, names, speaker, name, seed=None):
    """
    Train one model with one speaker held out; return its accuracy with the
    test speaker calibrated (own statistics) and uncalibrated.
    df is normalized per speaker; raw is the same table before that.
    seed is the VQC's starting weights (the SVMs are deterministic).
    """
    test = (df["speaker_id"] == speaker).to_numpy()
    X, y = df[names].to_numpy(), df["label"].to_numpy()
    groups = df["speaker_id"].to_numpy()
    X_train, y_train, X_test, y_test = X[~test], y[~test], X[test], y[test]
    X_test_uncal = uncalibrated_test(raw, names, test)

    runners = {
        "SVM (all features)": lambda: run_svm_full(X_train, y_train, groups[~test]),
        "SVM (3 LDA inputs)": lambda: run_svm_lda(X_train, y_train),
        VQC: lambda: run_vqc(X_train, y_train, seed=seed),
        VQC_QNG: lambda: run_vqc_qng(X_train, y_train, seed=seed),
    }

    start = time.perf_counter()
    predict = runners[name]()          # trains the model
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predictions = predict(X_test)      # classifies every test recording
    infer_ms = 1000 * (time.perf_counter() - start) / len(X_test)

    result = {
        "speaker": speaker,
        "model": name,
        "seed": seed,
        "n_test": int(test.sum()),
        "acc": accuracy_score(y_test, predictions),
        "uncal": accuracy_score(y_test, predict(X_test_uncal)),
        "train_s": train_seconds,
        "infer_ms": infer_ms,
    }
    label = name if seed is None else f"{name} seed {seed}"
    print(
        f"  {speaker}: {label:<28} acc {result['acc']:.4f} "
        f"(uncalibrated {result['uncal']:.4f}) | "
        f"train {train_seconds:.1f}s | inference {infer_ms:.2f} ms/recording",
        flush=True,
    )
    return result


def format_report(results, models, seeds, preset, n_features):
    speakers = sorted({r["speaker"] for r in results})
    n_test = {r["speaker"]: r["n_test"] for r in results}

    def pick(model, seed, speaker, key):
        return next(
            r[key] for r in results
            if r["model"] == model and r["seed"] == seed and r["speaker"] == speaker
        )

    # One row per SVM, one per VQC seed, then the VQC mean over seeds.
    rows = [(m, None, m) for m in models if m not in QUANTUM]
    short = {VQC: "VQC", VQC_QNG: "QNG"}

    lines = [
        "Leave-one-speaker-out comparison",
        f"Features: {preset} ({n_features}), per-speaker normalization, "
        f"shrinkage LDA -> {DEFAULT_COMPONENTS} inputs for the 3-input models",
        "",
    ]
    header = [
        f"{'Model':<24}" + "".join(f"{s:>14}" for s in speakers) + f"{'Mean':>10}",
        f"{'(test recordings)':<24}" + "".join(f"{n_test[s]:>14}" for s in speakers),
    ]

    def table(key):
        lines.extend(header)
        for model, seed, label in rows:
            accs = [pick(model, seed, s, key) for s in speakers]
            lines.append(f"{label:<24}" + "".join(f"{a:>14.4f}" for a in accs) + f"{np.mean(accs):>10.4f}")
        for quantum in (q for q in QUANTUM if q in models):
            per_seed = np.array([[pick(quantum, seed, s, key) for s in speakers] for seed in seeds])
            for seed, accs in zip(seeds, per_seed):
                label = f"{short[quantum]} seed {seed}"
                lines.append(f"{label:<24}" + "".join(f"{a:>14.4f}" for a in accs) + f"{accs.mean():>10.4f}")
            if len(seeds) > 1:
                means = per_seed.mean(axis=1)     # leave-one-speaker-out mean of each seed
                lines.append(
                    f"{f'{short[quantum]} mean of {len(seeds)} seeds':<24}"
                    + "".join(f"{a:>14.4f}" for a in per_seed.mean(axis=0))
                    + f"{means.mean():>10.4f}"
                )
                lines.append(
                    f"{'  std over seeds':<24}"
                    + "".join(f"{a:>14.4f}" for a in per_seed.std(axis=0))
                    + f"{means.std():>10.4f}"
                )

    table("acc")
    lines += [
        "",
        "Without calibration (test speaker normalized with the training speakers'",
        "average statistics, as for a new voice in the web demo):",
    ]
    table("uncal")
    lines += [
        "",
        "Time (mean over runs; simulated on CPU, runs in parallel):",
        f"{'Model':<24}{'Train (s)':>12}{'Inference (ms/recording)':>28}",
    ]
    for model in models:
        runs = [r for r in results if r["model"] == model]
        lines.append(
            f"{model:<24}{np.mean([r['train_s'] for r in runs]):>12.1f}"
            f"{np.mean([r['infer_ms'] for r in runs]):>28.3f}"
        )
    lines += [
        "  Inference time excludes audio loading and MFCC extraction (same for all models).",
        "",
        "Settings:",
        "  SVM (all features): StandardScaler + SVC, tuned by speaker-grouped CV",
        f"  SVM (3 LDA inputs): SVC {SVM_LDA_PARAMS}",
        f"  VQC: Ry encoding + RealAmplitudes(reps={VQC_ANSATZ_REPS}), COBYLA(maxiter={VQC_MAXITER}),",
        f"       seeds {list(seeds)} (starting weights), scored with exact probabilities",
        f"  QNG: same circuit and seeds, fidelity loss (1 - <psi|Pi_y|psi>), exact parameter-shift",
        f"       gradients, Quantum Natural Gradient lr={QNG_LR}, reg=0.01, max {QNG_MAXITER} steps",
        "",
        "Notes:",
        "  - Each column trains on the other speakers and tests on that speaker only.",
        "  - Calibrated: the test speaker is normalized with their own mean and std",
        "    over all their recordings (no labels used).",
        "  - VQC std over seeds: how much the result depends on the random starting",
        "    weights. The Mean column's std is over each seed's leave-one-speaker-out mean.",
        "  - The fixed settings above were chosen by trying several options on these",
        f"    same speakers, so all scores are slightly optimistic. With few test",
        f"    recordings ({min(n_test.values())} for the smallest speaker), "
        "differences of a few points are noise.",
    ]
    return "\n".join(lines) + "\n"


def main():
    all_models = ["SVM (all features)", "SVM (3 LDA inputs)", VQC, VQC_QNG]
    parser = argparse.ArgumentParser(description="Leave-one-speaker-out model comparison.")
    parser.add_argument("--preset", choices=sorted(PRESETS), default=DEFAULT_PRESET)
    parser.add_argument("--skip-vqc", action="store_true", help="Skip the slow COBYLA VQC (minutes per speaker).")
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2],
        help="VQC starting-weight seeds; the VQC is trained once per seed (default: 0 1 2).",
    )
    args = parser.parse_args()
    models = [m for m in all_models if not (args.skip_vqc and m == VQC)]

    names = feature_names(PRESETS[args.preset])
    print(f"Extracting '{args.preset}' features ({len(names)} per recording)...")
    raw = extract_feature_table(PRESETS[args.preset], verbose=False, drop_duplicates=True)
    df = normalize_by_speaker(raw, names)
    speakers = sorted(df["speaker_id"].unique())
    if len(speakers) < 2:
        raise RuntimeError("Need at least 2 speakers for leave-one-speaker-out.")
    print(f"{len(df)} recordings, speakers: {speakers}\n")

    # Every (speaker, model, seed) run is independent: run them in parallel,
    # slow VQC runs first so they start right away.
    tasks = [(s, q, seed) for q in QUANTUM if q in models for s in speakers for seed in args.seeds]
    tasks += [(s, m, None) for s in speakers for m in models if m not in QUANTUM]
    results = Parallel(n_jobs=min(len(tasks), os.cpu_count() or 1))(
        delayed(evaluate)(df, raw, names, s, m, seed) for s, m, seed in tasks
    )

    report = format_report(results, models, args.seeds, args.preset, len(names))
    print("\n" + report)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Saved report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
