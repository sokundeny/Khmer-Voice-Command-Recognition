"""
Model service for the web demo.

Loads the reducer, the SVM and the VQC, extracts features for the whole
dataset once (cached), and evaluates both models on the held-out speaker
so the page shows metrics from the exact models it serves. Both models get
the same inputs: the reducer's 3 LDA values (the SVM on all 156 features
falls apart on a new voice without calibration; see train_svm --inputs).

Speaker normalization: both models expect features normalized with the
speaker's own mean and std. For dataset recordings we know the speaker, so
we use their real statistics. For a new voice (microphone or upload) we
have no calibration recordings, so we fall back to the average speaker:
the mean of the training speakers' means and stds. The page reports how
much accuracy that costs on the held-out speaker.

Quantum noise: the VQC also runs on a noisy simulator (gate and readout
errors like today's hardware, 1024 shots per clip), and again with readout
error mitigation, so the page shows what noise does to its answers.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (str(PROJECT_ROOT), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from features import (  # noqa: E402
    compute_features,
    extract_feature_table,
    feature_names,
)
from preprocess import LABELS, RAW_DIR, TRIM_TOP_DB, preprocess_audio  # noqa: E402
from reduce import REDUCER_PATH, reduced_csv_path  # noqa: E402
from src.train_vqc import NOISE_RATES, TrainedVQC  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"
SVM_PATH = MODELS_DIR / "svm_lda3.joblib"
# Trained with fidelity loss + Quantum Natural Gradient:
# uv run python -m src.train_vqc --optimizer qng --loss fidelity
VQC_PATH = MODELS_DIR / "vqc_model_lda3_qng_fidelity.joblib"
CACHE_PATH = MODELS_DIR / "web_feature_cache.joblib"
COMPARISON_PATH = PROJECT_ROOT / "results" / "comparison.txt"

KHMER = {"yes": "បាទ / ចាស", "no": "ទេ", "go": "ទៅ", "stop": "ឈប់"}
ENVELOPE_POINTS = 160
# Fixed shot noise: the same clip always gets the same noisy answer.
NOISE_SEED = 7


NO_SPEECH = "No speech heard. Record again and say one word: yes, no, go or stop."
# A word makes the loudest part of a clip much louder than the quietest
# (34.6 dB typical, 4.0 dB lowest over the dataset); steady room noise or
# hum stays within about 1 dB. Below these the clip is treated as silence.
MIN_SPEECH_CONTRAST_DB = 3.0
MIN_SPEECH_LEVEL_DBFS = -55.0


def _has_speech(audio: np.ndarray) -> bool:
    """False for silence or steady background noise with no word in it."""
    rms = librosa.feature.rms(y=audio, frame_length=400, hop_length=160)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-10))
    loud, quiet = np.percentile(db, 95), np.percentile(db, 10)
    return loud >= MIN_SPEECH_LEVEL_DBFS and loud - quiet >= MIN_SPEECH_CONTRAST_DB


def _read_comparison(vqc_prefix: str = "VQC", path: Path = COMPARISON_PATH) -> dict | None:
    """
    Leave-one-speaker-out results written by src.compare, for the Compare
    page: per held-out speaker, calibrated and uncalibrated, for the SVM on
    the LDA inputs and the VQC. None if the file is missing or not in the
    expected format; the page then leaves that section out.
    vqc_prefix picks the quantum rows trained like the served model
    ("QNG" for QNG + fidelity loss, "VQC" for COBYLA).
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        tables = []
        i = 0
        while i < len(lines):
            if lines[i].startswith("Model ") and lines[i].rstrip().endswith("Mean"):
                speakers = lines[i].split()[1:-1]
                n_test = [int(x) for x in lines[i + 1].split()[-len(speakers):]]
                rows, k = {}, len(speakers) + 1
                i += 2
                while i < len(lines) and lines[i].strip():
                    tokens = lines[i].split()
                    rows[" ".join(tokens[:-k])] = [float(x) for x in tokens[-k:]]
                    i += 1
                tables.append((speakers, n_test, rows))
            i += 1
        (speakers, n_test, calibrated), (_, _, uncalibrated) = tables[:2]

        rows = [n for n in calibrated if n.startswith(vqc_prefix)]             or [n for n in calibrated if n.startswith("VQC")]
        vqc = next((n for n in rows if " mean of " in n), rows[0])
        runs = int(vqc.split(" mean of ")[1].split()[0]) if " mean of " in vqc else 1

        def pick(rows: dict, name: str) -> dict:
            *per_speaker, mean = rows[name]
            return {"per_speaker": per_speaker, "mean": mean}

        return {
            "speakers": speakers,
            "n_test": n_test,
            "vqc_runs": runs,
            "calibrated": {"svm": pick(calibrated, "SVM (3 LDA inputs)"), "vqc": pick(calibrated, vqc)},
            "uncalibrated": {"svm": pick(uncalibrated, "SVM (3 LDA inputs)"), "vqc": pick(uncalibrated, vqc)},
        }
    except Exception:
        return None


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = np.exp(values - values.max())
    return shifted / shifted.sum()


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(LABELS)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    per_class = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "per_class_recall": {l: float(r) for l, r in zip(labels, per_class[1])},
        "per_class_support": {l: int(s) for l, s in zip(labels, per_class[3])},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


@dataclass
class Stats:
    mean: np.ndarray
    std: np.ndarray

    def apply(self, raw: np.ndarray) -> np.ndarray:
        return (raw - self.mean) / np.where(self.std == 0, 1, self.std)


class DemoService:
    def __init__(self) -> None:
        for path in (SVM_PATH, VQC_PATH, REDUCER_PATH):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing {path.name}. Train first: src.reduce, src.train_svm, src.train_vqc."
                )

        self.svm_saved = joblib.load(SVM_PATH)
        self.reducer = joblib.load(REDUCER_PATH)
        self.vqc_saved = joblib.load(VQC_PATH)
        self.vqc = TrainedVQC(self.vqc_saved)
        self.noisy = self.vqc.noisy_runner(seed=NOISE_SEED)

        if self.svm_saved.get("n_components") != self.reducer["n_components"]:
            raise RuntimeError("The SVM and reducer differ. Retrain: src.reduce, then src.train_svm.")
        self.config = self.reducer["feature_config"]
        self.drop_duplicates = bool(self.reducer.get("drop_duplicates", False))
        self.names = feature_names(self.config)

        self.total_files = sum(1 for _ in RAW_DIR.rglob("*.wav"))
        self.table = self._feature_table()
        self.test_speaker = self._test_speaker()
        self.speaker_stats = {
            speaker: Stats(
                group[self.names].to_numpy().mean(axis=0),
                group[self.names].to_numpy().std(axis=0),
            )
            for speaker, group in self.table.groupby("speaker_id")
        }
        train_speakers = [s for s in self.speaker_stats if s != self.test_speaker]
        self.train_speakers = sorted(train_speakers)
        self.generic_stats = Stats(
            np.mean([self.speaker_stats[s].mean for s in train_speakers], axis=0),
            np.mean([self.speaker_stats[s].std for s in train_speakers], axis=0),
        )
        self.evaluation = self._evaluate()

    # ---------- data ----------

    def _feature_table(self) -> pd.DataFrame:
        # Same recordings as training (duplicates dropped or not), so the
        # per-speaker statistics match the ones the models were trained with.
        wavs = sorted(str(p.relative_to(RAW_DIR)) for p in RAW_DIR.rglob("*.wav"))
        key = {"files": wavs, "names": self.names, "drop_duplicates": self.drop_duplicates}
        if CACHE_PATH.is_file():
            try:
                cached = joblib.load(CACHE_PATH)
            except Exception:  # truncated or corrupt cache (e.g. disk was full)
                print("Feature cache is unreadable; rebuilding it.", flush=True)
                cached = {}
            if all(cached.get(k) == v for k, v in key.items()):
                return cached["table"]
        print("Extracting features for every recording (first start only)...", flush=True)
        table = extract_feature_table(self.config, verbose=False, drop_duplicates=self.drop_duplicates)
        # Write to a temp file first so a failed write never leaves a broken cache.
        tmp = CACHE_PATH.with_suffix(".tmp")
        joblib.dump(key | {"table": table}, tmp)
        tmp.replace(CACHE_PATH)
        return table

    def _test_speaker(self) -> str:
        split = pd.read_csv(reduced_csv_path(self.reducer["n_components"], self.reducer["method"]))
        speakers = split.loc[split["split"] == "test", "speaker_id"].unique()
        if len(speakers) != 1:
            raise RuntimeError(f"Expected one held-out speaker, found {list(speakers)}")
        return str(speakers[0])

    # ---------- models ----------

    def _angles(self, normalized: np.ndarray) -> np.ndarray:
        """The reducer's LDA values (angles in [0, pi]): input to both models."""
        return self.reducer["pipeline"].transform(normalized)

    def _svm(self, normalized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        SVM labels from model.predict (one-vs-one voting, as in train_svm's
        report) and relative class scores: softmax of the decision values,
        in LABELS order. On a vote tie the two can rank classes differently,
        so the label always comes from predict.
        """
        model = self.svm_saved["model"]
        X = self._angles(normalized)
        labels = model.predict(X)
        decision = np.atleast_2d(model.decision_function(X))
        order = [list(model.classes_).index(l) for l in LABELS]
        return labels, np.array([_softmax(row[order]) for row in decision])

    def _vqc_order(self) -> list[int]:
        return [self.vqc.labels.index(l) for l in LABELS]

    def _vqc_scores(self, normalized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        angles = self._angles(normalized)
        proba = self.vqc.predict_proba(angles)
        return proba[:, self._vqc_order()], angles

    def _vqc_noisy(self, angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Noisy and mitigated class probabilities, in LABELS order."""
        noisy, mitigated = self.noisy.predict_proba(angles)
        order = self._vqc_order()
        return noisy[:, order], mitigated[:, order]

    def _evaluate(self) -> dict:
        test = self.table[self.table["speaker_id"] == self.test_speaker]
        raw = test[self.names].to_numpy()
        y = test["label"].to_numpy()
        labels = np.array(LABELS)

        result = {}
        for mode, stats in (
            ("calibrated", self.speaker_stats[self.test_speaker]),
            ("uncalibrated", self.generic_stats),
        ):
            normalized = stats.apply(raw)

            start = time.perf_counter()
            svm_pred, _ = self._svm(normalized)
            svm_ms = 1000 * (time.perf_counter() - start) / len(y)

            start = time.perf_counter()
            vqc_proba, angles = self._vqc_scores(normalized)
            vqc_pred = labels[vqc_proba.argmax(axis=1)]
            vqc_ms = 1000 * (time.perf_counter() - start) / len(y)

            start = time.perf_counter()
            noisy, mitigated = self._vqc_noisy(angles)
            noisy_ms = 1000 * (time.perf_counter() - start) / len(y)

            def quantum(proba: np.ndarray, ms: float) -> dict:
                pred = labels[proba.argmax(axis=1)]
                return _metrics(y, pred) | {
                    "inference_ms": ms,
                    # Noise mostly lowers confidence; accuracy moves only
                    # when it flips a near-tie, so report both.
                    "mean_confidence": float(proba.max(axis=1).mean()),
                    "changed_vs_ideal": int((pred != vqc_pred).sum()),
                }

            result[mode] = {
                "svm": _metrics(y, svm_pred) | {"inference_ms": svm_ms},
                "vqc": quantum(vqc_proba, vqc_ms),
                "vqc_noisy": quantum(noisy, noisy_ms),
                "vqc_mitigated": quantum(mitigated, noisy_ms),
            }
        return result

    # ---------- public ----------

    def info(self) -> dict:
        counts = self.table.groupby("speaker_id").size().to_dict()
        test = self.table[self.table["speaker_id"] == self.test_speaker]
        samples = [
            {"filename": row.filename, "label": row.label}
            for row in test.sort_values(["label", "filename"]).itertuples()
        ]
        svm_params = self.svm_saved["model"].get_params()
        return {
            "labels": list(LABELS),
            "khmer": KHMER,
            "dataset": {
                "recordings": int(len(self.table)),
                "duplicates_removed": int(self.total_files - len(self.table)),
                "speakers": {k: int(v) for k, v in sorted(counts.items())},
                "train_speakers": self.train_speakers,
                "test_speaker": self.test_speaker,
                "test_recordings": int(len(test)),
            },
            "models": {
                "svm": {
                    "name": "Classical SVM",
                    "inputs": int(self.svm_saved["n_components"]),
                    "kernel": svm_params["kernel"],
                    "detail": f"{svm_params['kernel'].upper() if svm_params['kernel'] == 'rbf' else svm_params['kernel'].capitalize()}"
                              f" kernel · C {svm_params['C']:g} · {self.svm_saved['n_components']} inputs",
                },
                "vqc": {
                    "name": "Quantum VQC",
                    "inputs": self.vqc.n_qubits,
                    "detail": f"{self.vqc.n_qubits} qubits · RealAmplitudes"
                              f" ×{self.vqc_saved['ansatz_reps']}"
                              + (" · QNG + fidelity loss" if self.vqc_saved.get("loss") == "fidelity" else "")
                              + " · statevector",
                },
            },
            "noise": {
                "shots": self.noisy.shots,
                "gate_1q": NOISE_RATES["p_1q"],
                "gate_2q": NOISE_RATES["p_2q"],
                "readout": NOISE_RATES["p_readout"],
            },
            "evaluation": self.evaluation,
            "all_speakers": _read_comparison(
                "QNG" if str(self.vqc_saved.get("optimizer", "")).startswith("QNG") else "VQC"
            ),
            "samples": samples,
        }

    def sample_path(self, filename: str) -> tuple[Path, str]:
        row = self.table[
            (self.table["filename"] == filename) & (self.table["speaker_id"] == self.test_speaker)
        ]
        if row.empty:
            raise KeyError(filename)
        label = str(row.iloc[0]["label"])
        return RAW_DIR / label / filename, label

    def predict(self, source: str | Path | BinaryIO, speaker: str | None = None) -> dict:
        audio, sr = preprocess_audio(source, trim_silence=False)
        if not _has_speech(audio):
            raise ValueError(NO_SPEECH)
        trimmed, (start, end) = librosa.effects.trim(audio, top_db=TRIM_TOP_DB)
        if len(trimmed) == 0 or not np.any(trimmed):
            raise ValueError(NO_SPEECH)

        raw = compute_features(trimmed.astype(np.float32), sr, self.config).reshape(1, -1)
        stats = self.speaker_stats[speaker] if speaker else self.generic_stats
        normalized = stats.apply(raw)

        t0 = time.perf_counter()
        svm_labels, svm_scores = self._svm(normalized)
        svm_ms = 1000 * (time.perf_counter() - t0)
        t0 = time.perf_counter()
        vqc_proba, angles = self._vqc_scores(normalized)
        vqc_ms = 1000 * (time.perf_counter() - t0)
        t0 = time.perf_counter()
        noisy, mitigated = self._vqc_noisy(angles)
        noisy_ms = 1000 * (time.perf_counter() - t0)

        # Peak envelope of the whole clip for the waveform drawing.
        chunks = np.array_split(np.abs(audio), ENVELOPE_POINTS)
        envelope = np.array([c.max() if len(c) else 0.0 for c in chunks])
        envelope = envelope / max(envelope.max(), 1e-9)

        def pack(label: str, scores: np.ndarray, ms: float) -> dict:
            return {
                "label": str(label),
                "scores": {l: float(s) for l, s in zip(LABELS, scores)},
                "inference_ms": ms,
            }

        return {
            "duration_s": len(audio) / sr,
            "speech": {"start_s": start / sr, "end_s": end / sr},
            "envelope": [round(float(v), 4) for v in envelope],
            "calibrated": speaker is not None,
            "svm": pack(svm_labels[0], svm_scores[0], svm_ms)
            | {"inputs": [float(a) for a in angles[0]]},
            "vqc": pack(LABELS[int(vqc_proba[0].argmax())], vqc_proba[0], vqc_ms)
            | {"angles": [float(a) for a in angles[0]]},
            "vqc_noisy": pack(LABELS[int(noisy[0].argmax())], noisy[0], noisy_ms),
            "vqc_mitigated": pack(LABELS[int(mitigated[0].argmax())], mitigated[0], noisy_ms),
        }
