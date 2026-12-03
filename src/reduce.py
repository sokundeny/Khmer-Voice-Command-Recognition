"""
Reduce MFCC features to a few values for the SVM and the VQC:
StandardScaler -> LDA (default, 3) or PCA -> rescale to [0, pi] (angles for Ry gates).

Run: uv run python -m src.reduce
"""

import argparse
from pathlib import Path
from typing import BinaryIO

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from features import (
    PRESETS,
    PROCESSED_DIR,
    extract_feature_table,
    extract_mfcc,
    feature_names,
    normalize_by_speaker,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
REDUCER_PATH = MODELS_DIR / "reducer.joblib"

# Best setup found with leave-one-speaker-out testing:
# MFCC + deltas over 3 time segments, duplicates removed ->
# per-speaker normalization -> shrinkage LDA to 3 values.
DEFAULT_PRESET = "segments3_deltas"
DEFAULT_COMPONENTS = 3
ANGLE_MAX = np.pi

# SVM on the 3 LDA values (train_svm --inputs lda, compare.py). Fixed
# rather than tuned by CV: the LDA has already seen every training
# speaker's labels, so CV scores on its output are inflated. Chosen with
# leave-one-speaker-out tests. class_weight="balanced" offsets "yes" having
# the most recordings (two Khmer words): "stop" recall 0.78 -> 0.82 with the
# same overall accuracy, fewer "stop" clips heard as "yes".
SVM_LDA_PARAMS = dict(kernel="rbf", gamma=0.1, C=10, class_weight="balanced")


# pca: keeps the directions with the most variation (unsupervised).
# lda: keeps the directions that best separate the 4 words (uses labels),
#      at most n_classes - 1 = 3 components.
METHODS = ("pca", "lda")
DEFAULT_METHOD = "lda"


def reduced_csv_path(
    n_components: int = DEFAULT_COMPONENTS,
    method: str = DEFAULT_METHOD,
) -> Path:
    return PROCESSED_DIR / f"features_{method}{n_components}.csv"


def make_reducer(
    n_components: int = DEFAULT_COMPONENTS,
    method: str = DEFAULT_METHOD,
    angle_max: float = ANGLE_MAX,
) -> Pipeline:
    """Standardize -> PCA or LDA -> rescale to [0, angle_max] (clip keeps new data in range)."""

    if method == "lda":
        # Shrinkage regularizes the covariance estimate, so LDA overfits
        # less to the few training speakers (+5 points on unseen speakers).
        reduce_step = LinearDiscriminantAnalysis(
            n_components=n_components, solver="eigen", shrinkage="auto"
        )
    elif method == "pca":
        reduce_step = PCA(n_components=n_components)
    else:
        raise ValueError(f"Unknown method: {method}")

    return Pipeline([
        ("scale", StandardScaler()),
        ("reduce", reduce_step),
        ("angle", MinMaxScaler(feature_range=(0.0, angle_max), clip=True)),
    ])


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 0,
    test_speaker: str | None = None,
) -> np.ndarray:
    """
    Return True for test recordings. Holds out whole speakers if there
    are 2+, otherwise splits at random keeping the class balance.
    test_speaker picks the held-out speaker by name instead.
    """

    indices = np.arange(len(df))
    speakers = df["speaker_id"].to_numpy()

    if test_speaker is not None:
        if test_speaker not in speakers:
            raise ValueError(f"Unknown speaker: {test_speaker}")
        return speakers == test_speaker

    if len(np.unique(speakers)) >= 2:
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=seed
        )
        _, test_idx = next(splitter.split(indices, groups=speakers))
    else:
        _, test_idx = train_test_split(
            indices,
            test_size=test_size,
            stratify=df["label"],
            random_state=seed,
        )

    is_test = np.zeros(len(df), dtype=bool)
    is_test[test_idx] = True
    return is_test


def fit_and_save(
    preset: str = DEFAULT_PRESET,
    n_components: int = DEFAULT_COMPONENTS,
    test_size: float = 0.2,
    seed: int = 0,
    speaker_norm: bool = True,
    test_speaker: str | None = None,
    method: str = DEFAULT_METHOD,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """Fit the reducer on training data and save it with the reduced features."""

    config = PRESETS[preset]
    names = feature_names(config)

    print(f"Extracting '{preset}' features ({len(names)} per recording)...")
    df = extract_feature_table(config, verbose=False, drop_duplicates=drop_duplicates)
    if speaker_norm:
        print("Normalizing features per speaker.")
        df = normalize_by_speaker(df, names)

    is_test = split_train_test(df, test_size, seed, test_speaker)
    X = df[names].to_numpy()

    y = df["label"].to_numpy()
    reducer = make_reducer(n_components, method).fit(X[~is_test], y[~is_test])
    X_reduced = reducer.transform(X)

    explained = reducer.named_steps["reduce"].explained_variance_ratio_

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": reducer,
            "preset": preset,
            "feature_config": config,
            "n_components": n_components,
            "method": method,
            "speaker_norm": speaker_norm,
            "drop_duplicates": drop_duplicates,
        },
        REDUCER_PATH,
    )

    out = df[["filename", "speaker_id", "label"]].copy()
    out["split"] = np.where(is_test, "test", "train")
    for i in range(n_components):
        out[f"pc{i + 1}"] = X_reduced[:, i]

    csv_path = reduced_csv_path(n_components, method)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(csv_path, index=False)

    train_speakers = sorted(out.loc[~is_test, "speaker_id"].unique())
    test_speakers = sorted(out.loc[is_test, "speaker_id"].unique())

    print(f"\nTrain: {(~is_test).sum()} recordings, speakers {train_speakers}")
    print(f"Test:  {is_test.sum()} recordings, speakers {test_speakers}")
    if train_speakers == test_speakers:
        print("Note: same speaker(s) in train and test, so scores will be "
              "optimistic until more speakers are recorded.")

    print(f"\n{method.upper()} variance kept per component: "
          f"{', '.join(f'{v:.1%}' for v in explained)} "
          f"(total {explained.sum():.1%})")
    print(f"Values rescaled to [0, pi] for Ry(x) angle encoding.")
    print(f"\nSaved reducer to:  {REDUCER_PATH}")
    print(f"Saved features to: {csv_path}")

    return out


def load_reducer(path: Path = REDUCER_PATH) -> dict:
    """Load the reducer saved by fit_and_save()."""

    if not Path(path).is_file():
        raise FileNotFoundError(
            f"No reducer at {path}. Run: uv run python -m src.reduce"
        )
    return joblib.load(path)


def transform_audio(
    file_path: str | Path | BinaryIO,
    reducer: dict,
    speaker_stats: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """
    Turn one recording into its reduced features (web app, inference).

    If the reducer was fit with speaker normalization, pass speaker_stats
    = (mean, std) of the speaker's raw MFCC features, computed from a few
    calibration recordings (see speaker_stats_from_files()).
    """

    features = extract_mfcc(file_path, reducer["feature_config"])
    if reducer.get("speaker_norm"):
        if speaker_stats is None:
            raise ValueError(
                "This reducer uses speaker normalization: pass speaker_stats "
                "from a few calibration recordings of the speaker."
            )
        mean, std = speaker_stats
        features = (features - mean) / np.where(std == 0, 1, std)
    return reducer["pipeline"].transform(features.reshape(1, -1))[0]


def speaker_stats_from_files(
    files: list[str | Path],
    reducer: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of raw MFCC features over a speaker's calibration files."""

    X = np.array([extract_mfcc(f, reducer["feature_config"]) for f in files])
    return X.mean(axis=0), X.std(axis=0)


def load_reduced_features(
    n_components: int = DEFAULT_COMPONENTS,
    method: str = DEFAULT_METHOD,
):
    """Return X_train, X_test, y_train, y_test. All models use this split."""

    csv_path = reduced_csv_path(n_components, method)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"No reduced features at {csv_path}. "
            "Run: uv run python -m src.reduce"
        )

    df = pd.read_csv(csv_path)
    columns = [f"pc{i + 1}" for i in range(n_components)]
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    return (
        train[columns].to_numpy(),
        test[columns].to_numpy(),
        train["label"].to_numpy(),
        test["label"].to_numpy(),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fit LDA or PCA reduction for the SVM and the VQC."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default=DEFAULT_PRESET,
        help=f"Feature set to reduce (default: {DEFAULT_PRESET}).",
    )
    parser.add_argument(
        "--components",
        type=int,
        default=DEFAULT_COMPONENTS,
        help="Number of components, i.e. qubits (default: 4; LDA max 3).",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default=DEFAULT_METHOD,
        help=f"Reduction method (default: {DEFAULT_METHOD}).",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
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

    fit_and_save(
        args.preset,
        args.components,
        args.test_size,
        args.seed,
        speaker_norm=not args.no_speaker_norm,
        test_speaker=args.test_speaker,
        method=args.method,
        drop_duplicates=not args.keep_duplicates,
    )


if __name__ == "__main__":
    main()
