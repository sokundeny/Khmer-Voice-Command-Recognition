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
    GroupShuffleSplit,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import build_feature_dataset
from src.preprocess import LABELS, RAW_DIR


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "svm_model.joblib"
REPORT_PATH = PROJECT_ROOT / "results" / "svm_report.txt"

RANDOM_STATE = 42
TEST_SIZE = 0.2
MIN_SPEAKERS_FOR_SPLIT = 3

# The 26 feature columns made by features.py
FEATURE_COLUMNS = (
    [f"mfcc_{i}_mean" for i in range(1, 14)]
    + [f"mfcc_{i}_std" for i in range(1, 14)]
)


def load_features() -> pd.DataFrame:
    """
    Build the MFCC table from every WAV in data/raw (always fresh).
    """

    if not RAW_DIR.is_dir() or not any(RAW_DIR.rglob("*.wav")):
        raise FileNotFoundError(
            "No WAV files in data/raw. Run: uv run python scripts/download_dataset.py"
        )

    return build_feature_dataset()


def split_dataset(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (train_index, test_index).

    - 3+ speakers: speaker-independent split (a speaker is only in train OR test)
    - fewer speakers: normal stratified split (with a warning)
    """

    y = df["label"]
    speakers = df["speaker_id"]

    if speakers.nunique() >= MIN_SPEAKERS_FOR_SPLIT:
        # Every class must appear in both parts, otherwise try another seed.
        for seed in range(RANDOM_STATE, RANDOM_STATE + 50):
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=TEST_SIZE, random_state=seed
            )
            train_idx, test_idx = next(splitter.split(df, y, groups=speakers))
            if y.iloc[train_idx].nunique() == y.nunique() and (
                y.iloc[test_idx].nunique() == y.nunique()
            ):
                break

        print("Split type: speaker-independent")
        return train_idx, test_idx

    print(
        f"[WARNING] Only {speakers.nunique()} speaker(s) found. "
        "Using a normal stratified split, so the result is NOT speaker-independent."
    )
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return train_idx, test_idx


def build_model(y_train: pd.Series) -> GridSearchCV:
    """
    Standardize features, then SVM. GridSearchCV tries a few settings.
    """

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(random_state=RANDOM_STATE)),
    ])

    param_grid = {
        "svm__kernel": ["linear", "rbf"],
        "svm__C": [0.1, 1, 10, 100],
        "svm__gamma": ["scale"],
    }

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


def train_svm() -> None:
    """
    Full pipeline: load features -> split -> train -> evaluate -> save.
    """

    df = load_features()
    print(f"Loaded {len(df)} recordings from {df['speaker_id'].nunique()} speaker(s).")
    print(df["label"].value_counts().to_string())

    train_idx, test_idx = split_dataset(df)

    X = df[FEATURE_COLUMNS]
    y = df["label"]

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    print(f"Train: {len(X_train)} recordings | Test: {len(X_test)} recordings")

    model = build_model(y_train)
    model.fit(X_train, y_train)

    print(f"\nBest settings: {model.best_params_}")
    print(f"Best CV F1 (macro): {model.best_score_:.4f}\n")

    report = evaluate_model(model, X_test, y_test)
    print(report)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model.best_estimator_, MODEL_PATH)
    REPORT_PATH.write_text(
        f"Best settings: {model.best_params_}\n\n{report}\n", encoding="utf-8"
    )

    print(f"\nSaved model to : {MODEL_PATH}")
    print(f"Saved report to: {REPORT_PATH}")


def predict_file(file_path: str | Path) -> str:
    """
    Predict the class (yes/no/go/stop) of one WAV file with the saved model.
    """

    from src.features import extract_mfcc

    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Model not found. Run train_svm first.")

    model = joblib.load(MODEL_PATH)
    features = extract_mfcc(file_path).reshape(1, -1)
    features = pd.DataFrame(features, columns=FEATURE_COLUMNS)

    return str(model.predict(features)[0])


if __name__ == "__main__":
    train_svm()