import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import (
    PRESETS,
    extract_feature_table,
    feature_names,
    normalize_by_speaker,
)
from src.preprocess import LABELS, RAW_DIR
from src.reduce import (
    DEFAULT_COMPONENTS,
    SVM_LDA_PARAMS,
    load_reducer,
    make_reducer,
    reduced_csv_path,
    split_train_test,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# SVM on all MFCC features (--inputs features).
MODEL_PATH = PROJECT_ROOT / "models" / "svm_model.joblib"
REPORT_PATH = PROJECT_ROOT / "results" / "svm_report.txt"
# SVM on the reducer's LDA values, the same inputs as the VQC
# (--inputs lda, the default). This is the one the web demo serves.


def lda_model_path(n_components: int = DEFAULT_COMPONENTS) -> Path:
    return PROJECT_ROOT / "models" / f"svm_lda{n_components}.joblib"


def lda_report_path(n_components: int = DEFAULT_COMPONENTS) -> Path:
    return PROJECT_ROOT / "results" / f"svm_report_lda{n_components}.txt"

RANDOM_STATE = 42

DEFAULT_PRESET = "segments3_deltas"


def load_features(preset: str = DEFAULT_PRESET, drop_duplicates: bool = True) -> pd.DataFrame:
    """
    Build the MFCC table from every WAV in data/raw (always fresh).
    """

    if not RAW_DIR.is_dir() or not any(RAW_DIR.rglob("*.wav")):
        raise FileNotFoundError(
            "No WAV files in data/raw. Run: uv run python scripts/download_dataset.py"
        )

    return extract_feature_table(PRESETS[preset], verbose=False, drop_duplicates=drop_duplicates)


def split_dataset(
    df: pd.DataFrame,
    test_speaker: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (train_index, test_index).

    Uses the same split as reduce.py, so the SVM and the quantum models
    are always tested on the same recordings (same held-out speaker).
    """

    is_test = split_train_test(df, test_speaker=test_speaker)
    speakers = df["speaker_id"]
    print(
        f"Split type: speaker-independent | test speakers: "
        f"{sorted(speakers[is_test].unique())}"
    )
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)


def build_model(y_train: pd.Series, groups_train: pd.Series) -> GridSearchCV:
    """
    Standardize features, then SVM. GridSearchCV tries a few settings.
    """

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        # probability=True enables predict_proba (4 class probabilities for the UI).
        ("svm", SVC(probability=True, random_state=RANDOM_STATE)),
    ])

    param_grid = {
        "svm__kernel": ["linear", "rbf"],
        "svm__C": [0.1, 1, 10, 100],
        "svm__gamma": ["scale"],
    }

    # Validate on speakers the model has not seen, otherwise the CV score
    # is inflated by the same voice being in both folds.
    n_speakers = groups_train.nunique()
    if n_speakers >= 2:
        cv = GroupKFold(n_splits=min(5, n_speakers))
    else:
        # Folds cannot be more than the smallest class size.
        n_splits = min(5, int(y_train.value_counts().min()))
        if n_splits < 2:
            raise RuntimeError("Not enough recordings per class to train. Add more data.")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    return GridSearchCV(pipeline, param_grid, cv=cv, scoring="f1_macro")


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> str:
    """
    Return a text report with accuracy, precision, recall, F1 and confusion matrix.
    """

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=list(LABELS), average="macro", zero_division=0
    )
    matrix = confusion_matrix(y_test, y_pred, labels=list(LABELS))

    lines = [
        "SVM evaluation (test set)",
        f"Accuracy         : {accuracy:.4f}",
        f"Precision (macro): {precision:.4f}",
        f"Recall (macro)   : {recall:.4f}",
        f"F1-score (macro) : {f1:.4f}",
        "",
        "Classification report:",
        classification_report(
            y_test, y_pred, labels=list(LABELS), zero_division=0
        ),
        f"Confusion matrix (rows = true, columns = predicted, order = {list(LABELS)}):",
        str(matrix),
    ]
    return "\n".join(lines)


def fit_full_model(train: pd.DataFrame, feature_columns: list[str]):
    """SVM on all features, tuned by speaker-grouped CV."""

    model = build_model(train["label"], train["speaker_id"])
    return model.fit(train[feature_columns], train["label"], groups=train["speaker_id"])


def fit_lda_model(train: pd.DataFrame, feature_columns: list[str]) -> Pipeline:
    """Reducer (standardize -> LDA -> angles) refit on train, then the SVM."""

    model = Pipeline([
        ("reduce", make_reducer(DEFAULT_COMPONENTS, "lda")),
        ("svm", SVC(**SVM_LDA_PARAMS, random_state=RANDOM_STATE)),
    ])
    return model.fit(train[feature_columns], train["label"])


def leave_one_speaker_out(
    df: pd.DataFrame,
    feature_columns: list[str],
    fit=fit_full_model,
) -> str:
    """
    Train once per speaker with that speaker held out, and report the
    accuracy on each one. With few speakers this is far more reliable
    than a single split, because one test speaker is a small, noisy sample.
    fit(train_df, feature_columns) returns a fitted model.
    """

    lines = ["Leave-one-speaker-out accuracy:"]
    accuracies = []
    for speaker in sorted(df["speaker_id"].unique()):
        test = (df["speaker_id"] == speaker).to_numpy()
        model = fit(df[~test], feature_columns)
        accuracy = accuracy_score(
            df.loc[test, "label"], model.predict(df.loc[test, feature_columns])
        )
        accuracies.append(accuracy)
        lines.append(f"  {speaker} ({test.sum():3d} recordings): {accuracy:.4f}")
    lines.append(f"  Mean: {np.mean(accuracies):.4f}")
    return "\n".join(lines)


def train_svm(
    preset: str = DEFAULT_PRESET,
    speaker_norm: bool = True,
    test_speaker: str | None = None,
    drop_duplicates: bool = True,
) -> None:
    """
    Full pipeline: load features -> split -> train -> evaluate -> save.
    """

    feature_columns = feature_names(PRESETS[preset])

    df = load_features(preset, drop_duplicates)
    print(f"Loaded {len(df)} recordings from {df['speaker_id'].nunique()} speaker(s).")
    print(df["label"].value_counts().to_string())

    if speaker_norm:
        print("Normalizing features per speaker.")
        df = normalize_by_speaker(df, feature_columns)

    train_idx, test_idx = split_dataset(df, test_speaker)

    X = df[feature_columns]
    y = df["label"]

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    print(f"Train: {len(X_train)} recordings | Test: {len(X_test)} recordings")

    groups_train = df["speaker_id"].iloc[train_idx]
    model = build_model(y_train, groups_train)
    model.fit(X_train, y_train, groups=groups_train)

    print(f"\nBest settings: {model.best_params_}")
    print(f"Best CV F1 (macro): {model.best_score_:.4f}\n")

    report = evaluate_model(model, X_test, y_test)
    if df["speaker_id"].nunique() >= 2:
        report += "\n\n" + leave_one_speaker_out(df, feature_columns)
    report = (
        f"Features: {preset} ({len(feature_columns)}), "
        f"speaker normalization: {'on' if speaker_norm else 'off'}, "
        f"duplicates: {'removed' if drop_duplicates else 'kept'}\n\n{report}"
    )
    print(report)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model.best_estimator_,
            "preset": preset,
            "feature_columns": feature_columns,
            "speaker_norm": speaker_norm,
            "drop_duplicates": drop_duplicates,
        },
        MODEL_PATH,
    )
    REPORT_PATH.write_text(
        f"Best settings: {model.best_params_}\n\n{report}\n", encoding="utf-8"
    )

    print(f"\nSaved model to : {MODEL_PATH}")
    print(f"Saved report to: {REPORT_PATH}")


def train_svm_lda() -> None:
    """
    SVM on the reducer's LDA values: the same inputs, split and speaker
    normalization as the VQC (run src.reduce first). Unlike the SVM on all
    156 features, it holds up on a new voice without calibration.
    """

    reducer = load_reducer()
    if reducer["method"] != "lda":
        raise RuntimeError("The saved reducer is not LDA. Run: uv run python -m src.reduce --method lda")
    n = reducer["n_components"]
    columns = [f"pc{i + 1}" for i in range(n)]

    df = pd.read_csv(reduced_csv_path(n, "lda"))
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    print(
        f"Train: {len(train)} recordings, speakers {sorted(train['speaker_id'].unique())} | "
        f"Test: {len(test)} recordings, speakers {sorted(test['speaker_id'].unique())}"
    )

    model = SVC(**SVM_LDA_PARAMS, random_state=RANDOM_STATE)
    model.fit(train[columns].to_numpy(), train["label"].to_numpy())
    report = evaluate_model(model, test[columns].to_numpy(), test["label"])

    # Leave-one-speaker-out refits the reducer each time, so it needs the
    # full features (normalized like the reducer's were).
    feature_columns = feature_names(PRESETS[reducer["preset"]])
    full = load_features(reducer["preset"], reducer["drop_duplicates"])
    if reducer["speaker_norm"]:
        full = normalize_by_speaker(full, feature_columns)
    if full["speaker_id"].nunique() >= 2:
        report += "\n\n" + leave_one_speaker_out(full, feature_columns, fit=fit_lda_model)

    report = (
        f"Inputs: {n} LDA values from the reducer ({reducer['preset']}, "
        f"speaker normalization: {'on' if reducer['speaker_norm'] else 'off'}, "
        f"duplicates: {'removed' if reducer['drop_duplicates'] else 'kept'})\n"
        f"SVM settings: {SVM_LDA_PARAMS}\n\n{report}"
    )
    print(report)

    model_path, report_path = lda_model_path(n), lda_report_path(n)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "inputs": "lda", "n_components": n}, model_path)
    report_path.write_text(report + "\n", encoding="utf-8")

    print(f"\nSaved model to : {model_path}")
    print(f"Saved report to: {report_path}")


def predict_file(
    file_path: str | Path,
    calibration_files: list[str | Path] | None = None,
) -> str:
    """
    Predict the class (yes/no/go/stop) of one WAV file with the saved model.

    If the model uses speaker normalization, pass calibration_files: a few
    recordings of the same speaker (any words), used to get their mean/std.
    """

    from src.features import extract_mfcc

    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Model not found. Run train_svm first.")

    saved = joblib.load(MODEL_PATH)
    config = PRESETS[saved["preset"]]
    features = extract_mfcc(file_path, config)

    if saved["speaker_norm"]:
        if not calibration_files:
            raise ValueError(
                "This model uses speaker normalization: pass a few "
                "calibration recordings of the speaker."
            )
        calibration = np.array([extract_mfcc(f, config) for f in calibration_files])
        std = calibration.std(axis=0)
        features = (features - calibration.mean(axis=0)) / np.where(std == 0, 1, std)

    features = pd.DataFrame(features.reshape(1, -1), columns=saved["feature_columns"])
    return str(saved["model"].predict(features)[0])


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the SVM.")
    parser.add_argument(
        "--inputs",
        choices=["lda", "features"],
        default="lda",
        help="lda (default): the reducer's LDA values, same as the VQC; run "
             "src.reduce first. features: all MFCC features. The options "
             "below only apply to features; lda takes them from the reducer.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default=DEFAULT_PRESET,
        help=f"Feature set (default: {DEFAULT_PRESET}).",
    )
    parser.add_argument(
        "--no-speaker-norm",
        action="store_true",
        help="Skip per-speaker normalization.",
    )
    parser.add_argument(
        "--test-speaker",
        help="Hold out this speaker for testing, e.g. speaker_001.",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep recordings that copy another take (volume or noise changed).",
    )
    args = parser.parse_args()

    if args.inputs == "lda":
        if args.preset != DEFAULT_PRESET or args.no_speaker_norm or args.test_speaker or args.keep_duplicates:
            parser.error(
                "--inputs lda uses the reducer's preset, split and normalization; "
                "pass those options to src.reduce instead."
            )
        train_svm_lda()
        return

    train_svm(args.preset, not args.no_speaker_norm, args.test_speaker, not args.keep_duplicates)


if __name__ == "__main__":
    main()