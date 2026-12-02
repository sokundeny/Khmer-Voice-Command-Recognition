import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import build_feature_dataset, extract_mfcc
from preprocess import LABELS, RAW_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42
TEST_SIZE = 0.2
MIN_SPEAKERS = 3


def model_name(n_components: int | None, balance: bool) -> str:
    """
    Return the file name stem that identifies a model variant.
    """

    name = "svm" if n_components is None else f"svm_pca{n_components}"
    return f"{name}_balanced" if balance else name


def get_paths(name: str) -> tuple[Path, Path]:
    """
    Return the model path and the report path.
    """

    return MODELS_DIR / f"{name}_model.joblib", RESULTS_DIR / f"{name}_report.txt"


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if c.startswith("mfcc_") and (c.endswith("_mean") or c.endswith("_std"))
    ]


def check_feature_order(df: pd.DataFrame, columns: list[str]) -> None:
    """
    Check extract_mfcc returns features in the same order as the columns.
    """

    row = df.iloc[0]
    clip = RAW_DIR / row["label"] / row["filename"]

    if not np.allclose(extract_mfcc(clip), row[columns].to_numpy(dtype=float)):
        raise RuntimeError("Feature order mismatch between extract_mfcc and the CSV columns.")


def load_features() -> pd.DataFrame:
    """
    Build the MFCC table from data/raw.
    """

    if not RAW_DIR.is_dir() or not any(RAW_DIR.rglob("*.wav")):
        raise FileNotFoundError(
            "No WAV files in data/raw. Run: uv run python scripts/download_dataset.py"
        )

    return build_feature_dataset()


def split_dataset(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Return train and test row indexes (80/20), stratified by speaker and word.
    """

    strata = df["speaker_id"] + "_" + df["label"]
    try:
        return train_test_split(
            np.arange(len(df)), test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strata
        )
    except ValueError:  # speaker-word group has a single clip
        return train_test_split(
            np.arange(len(df)), test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"]
        )


def balance_weights(speakers: pd.Series, labels: pd.Series) -> np.ndarray:
    """
    Give every speaker-and-word group the same total weight.
    """

    groups = speakers + "_" + labels
    weights = 1.0 / groups.map(groups.value_counts())
    return (weights / weights.mean()).to_numpy()


def build_model(
    y_train: pd.Series,
    speakers_train: pd.Series,
    n_components: int | None = None,
) -> GridSearchCV:
    """
    Build the tuned pipeline: scaler, optional PCA, SVM.
    """

    steps = [("scaler", StandardScaler())]
    if n_components is not None:
        steps.append(("pca", PCA(n_components=n_components, random_state=RANDOM_STATE)))
    steps.append(("svm", SVC(class_weight="balanced", random_state=RANDOM_STATE)))

    param_grid = [
        {"svm__kernel": ["linear"], "svm__C": [0.001, 0.01, 0.1, 1, 10]},
        {
            "svm__kernel": ["rbf"],
            "svm__C": [0.001, 0.01, 0.1, 1, 10],
            "svm__gamma": ["scale", 0.01, 0.1, 1],
        },
    ]

    # Tune on unseen speakers, so the chosen settings do not memorize voices.
    n_speakers = speakers_train.nunique()
    if n_speakers >= 2:
        cv = GroupKFold(n_splits=min(5, n_speakers))
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    return GridSearchCV(Pipeline(steps), param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)


def fit_model(search: GridSearchCV, X, y, speakers: pd.Series, balance: bool) -> None:
    """
    Fit the search with speaker-based folds and optional speaker balancing.
    """

    groups = speakers if isinstance(search.cv, GroupKFold) else None
    weights = {"svm__sample_weight": balance_weights(speakers, y)} if balance else {}
    search.fit(X, y, groups=groups, **weights)


def describe_pca(pca: PCA, columns: list[str]) -> list[str]:
    """
    Describe what each PCA feature is made of.
    """

    lines = ["PCA features (top 3 original features of each):"]

    for number, (ratio, loadings) in enumerate(
        zip(pca.explained_variance_ratio_, pca.components_), start=1
    ):
        top = np.argsort(np.abs(loadings))[::-1][:3]
        parts = ", ".join(f"{columns[i]} ({loadings[i]:+.2f})" for i in top)
        lines.append(f"  PC{number}: keeps {ratio:.1%} of the variance | {parts}")

    lines.append(f"  Total variance kept: {pca.explained_variance_ratio_.sum():.1%}")
    return lines


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> str:
    """
    Return a text report of the test metrics.
    """

    y_pred = model.predict(X_test)
    labels = list(LABELS)

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, average="macro", zero_division=0
    )

    lines = [
        "Seen-speaker test (stratified 80/20 split)",
        f"Accuracy         : {accuracy:.4f}",
        f"Precision (macro): {precision:.4f}",
        f"Recall (macro)   : {recall:.4f}",
        f"F1-score (macro) : {f1:.4f}",
        "",
        classification_report(y_test, y_pred, labels=labels, zero_division=0),
        f"Confusion matrix (rows = true, columns = predicted, order = {labels}):",
        str(confusion_matrix(y_test, y_pred, labels=labels)),
    ]
    return "\n".join(lines)


def leave_one_speaker_out(
    df: pd.DataFrame,
    columns: list[str],
    n_components: int | None,
    balance: bool,
) -> tuple[list[str], float | None]:
    """
    Test each speaker as the unseen one; return the report lines and the average F1.
    """

    speakers = df["speaker_id"]
    if speakers.nunique() < MIN_SPEAKERS:
        return ["Unseen-speaker test: skipped (needs at least 3 speakers)."], None

    X, y = df[columns], df["label"]
    scores, true_labels, predicted_labels = [], [], []
    lines = ["Unseen-speaker test (leave-one-speaker-out):"]

    for speaker in sorted(speakers.unique()):
        test_mask = (speakers == speaker).to_numpy()
        train_mask = ~test_mask
        speakers_train = speakers.iloc[train_mask]

        model = build_model(y.iloc[train_mask], speakers_train, n_components)
        fit_model(model, X.iloc[train_mask], y.iloc[train_mask], speakers_train, balance)
        predicted = model.predict(X.iloc[test_mask])
        y_test = y.iloc[test_mask]

        accuracy = accuracy_score(y_test, predicted)
        f1 = f1_score(y_test, predicted, average="macro", zero_division=0)
        scores.append((accuracy, f1))
        lines.append(
            f"  {speaker}: accuracy {accuracy:.3f}, macro F1 {f1:.3f} ({len(y_test)} clips)"
        )
        true_labels.extend(y_test.tolist())
        predicted_labels.extend(predicted.tolist())

    average_accuracy, average_f1 = np.mean(scores, axis=0)
    labels = list(LABELS)
    lines += [
        f"  Average over speakers: accuracy {average_accuracy:.3f}, macro F1 {average_f1:.3f}",
        f"  All clips pooled: accuracy {accuracy_score(true_labels, predicted_labels):.3f}",
        "",
        f"Pooled confusion matrix (rows = true, columns = predicted, order = {labels}):",
        str(confusion_matrix(true_labels, predicted_labels, labels=labels)),
    ]
    return lines, float(average_f1)


def train_svm(n_components: int | None = None, balance: bool = False) -> None:
    """
    Train, evaluate and save the SVM.
    """

    name = model_name(n_components, balance)
    model_path, report_path = get_paths(name)

    df = load_features()
    print(f"Loaded {len(df)} recordings from {df['speaker_id'].nunique()} speaker(s).")
    print(df["label"].value_counts().to_string())
    print("\nClips per speaker:")
    print(df["speaker_id"].value_counts().to_string())

    columns = get_feature_columns(df)
    check_feature_order(df, columns)
    print(f"\nModel: {name} | features used: {len(columns)} (order check passed)")

    train_idx, test_idx = split_dataset(df)
    X, y, speakers = df[columns], df["label"], df["speaker_id"]
    X_train, y_train, s_train = X.iloc[train_idx], y.iloc[train_idx], speakers.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
    print(f"Train: {len(X_train)} recordings | Test: {len(X_test)} recordings")

    model = build_model(y_train, s_train, n_components)
    fit_model(model, X_train, y_train, s_train, balance)
    print(f"\nBest settings: {model.best_params_}")

    report = evaluate_model(model, X_test, y_test)

    loso_lines, unseen_f1 = leave_one_speaker_out(df, columns, n_components, balance)
    report += "\n\n" + "\n".join(loso_lines)

    # Large gaps between these scores point to overfitting.
    train_f1 = f1_score(y_train, model.predict(X_train), average="macro", zero_division=0)
    test_f1 = f1_score(y_test, model.predict(X_test), average="macro", zero_division=0)
    check = f"Train {train_f1:.3f} | Seen-speaker test {test_f1:.3f}"
    if unseen_f1 is not None:
        check += f" | Unseen speakers {unseen_f1:.3f}"
    report += f"\n\nOverfitting check (macro F1):\n  {check}"
    if train_f1 - test_f1 > 0.2:
        report += "\n  [WARNING] Train is much higher than test: the model overfits the clips."
    if unseen_f1 is not None and test_f1 - unseen_f1 > 0.2:
        report += "\n  [WARNING] Unseen speakers score much lower: the model overfits voices."

    if n_components is not None:
        pca = model.best_estimator_.named_steps["pca"]
        report += "\n\n" + "\n".join(describe_pca(pca, columns))

    print(report)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model.best_estimator_, model_path)
    report_path.write_text(
        f"Model: {name}\nBest settings: {model.best_params_}\n\n{report}\n", encoding="utf-8"
    )

    print(f"\nSaved model : {model_path}")
    print(f"Saved report: {report_path}")


def predict_file(file_path: str | Path, name: str = "svm") -> str:
    """
    Predict the class of one WAV file with a saved model.
    """

    model_path, _ = get_paths(name)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}. Run train_svm first.")

    model = joblib.load(model_path)
    features = pd.DataFrame(
        extract_mfcc(file_path).reshape(1, -1), columns=model.feature_names_in_
    )
    return str(model.predict(features)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the classical SVM.")
    parser.add_argument(
        "--components", type=int, default=None, help="use PCA with this many features"
    )
    parser.add_argument(
        "--balance-speakers", action="store_true", help="give every speaker equal weight"
    )
    args = parser.parse_args()
    train_svm(args.components, args.balance_speakers)