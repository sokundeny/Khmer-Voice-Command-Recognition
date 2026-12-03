import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from preprocess import preprocess_audio, RAW_DIR, LABELS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = PROCESSED_DIR / "mfcc_features.csv"

@dataclass(frozen=True)
class FeatureConfig:
    """
    Settings for MFCC feature extraction.

    n_mfcc       Number of MFCC coefficients computed per frame.
    n_mels       Number of mel filters.
    n_fft        Frame length in samples (400 = 25 ms at 16 kHz).
    hop_length   Step between frames in samples (160 = 10 ms at 16 kHz).
    n_segments   Split each recording into this many equal time segments
                 and summarize each one separately, so the features keep
                 the order of sounds in the word. 1 = whole recording.
    deltas       Also add mean and std of the MFCC deltas (how each
                 coefficient changes from frame to frame).
    """

    n_mfcc:     int = 13
    n_mels:     int = 40
    n_fft:      int = 400
    hop_length: int = 160
    n_segments: int = 1
    deltas:     bool = False

    def __post_init__(self):
        if self.n_segments < 1:
            raise ValueError("n_segments must be at least 1")


# Feature sets.
# baseline:  mean and std of 13 MFCCs over the whole recording
#            = 13 x 2 = 26 features (the proposed pipeline).
# segments4: the same, computed separately for 4 time segments
#            = 13 x 2 x 4 = 104 features (tested improvement).
# deltas:    baseline + mean and std of the 13 MFCC deltas
#            = 13 x 4 = 52 features.
# segments3_deltas: deltas computed separately for 3 time segments
#            = 13 x 4 x 3 = 156 features. Keeps the order of sounds in the
#            word; best for both the SVM and the quantum models in
#            leave-one-speaker-out tests (see README, "Improving accuracy").
PRESETS = {
    "baseline": FeatureConfig(),
    "segments4": FeatureConfig(n_segments=4),
    "deltas": FeatureConfig(deltas=True),
    "segments3_deltas": FeatureConfig(n_segments=3, deltas=True),
}


def feature_names(config: FeatureConfig = FeatureConfig()) -> list[str]:
    """
    Column names in the same order as compute_features() output.

    Coefficients are numbered from 0, matching c0, c1, ... and the rows
    of the MFCC matrix: mfcc_0_mean, mfcc_0_std, ..., mfcc_12_std.
    With several segments, names get a prefix: seg1_mfcc_0_mean, ...
    """

    names = []
    for segment in range(1, config.n_segments + 1):
        prefix = f"seg{segment}_" if config.n_segments > 1 else ""

        for coefficient in range(config.n_mfcc):
            names.append(f"{prefix}mfcc_{coefficient}_mean")
            names.append(f"{prefix}mfcc_{coefficient}_std")

        if config.deltas:
            for coefficient in range(config.n_mfcc):
                names.append(f"{prefix}delta_{coefficient}_mean")
                names.append(f"{prefix}delta_{coefficient}_std")

    return names


def compute_features(
    audio: np.ndarray,
    sr: int,
    config: FeatureConfig = FeatureConfig(),
) -> np.ndarray:
    """
    Turn preprocessed audio into a fixed-length MFCC feature vector.
    """

    # Pad very short audio so there is at least one frame per segment.
    # Deltas need at least 3 frames.
    min_frames = max(config.n_segments, 3 if config.deltas else 1)
    min_length = config.n_fft + config.hop_length * (min_frames - 1)
    if len(audio) < min_length:
        audio = np.pad(audio, (0, min_length - len(audio)))

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=config.n_mfcc,
        n_mels=config.n_mels,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        center=False,
    )

    # mfcc has shape (n_mfcc, frames). Split the frames into equal
    # segments, e.g. 43 frames and 4 segments -> [0, 10, 21, 32, 43].
    frames = mfcc.shape[1]
    boundaries = np.linspace(0, frames, config.n_segments + 1).astype(int)

    matrices = [mfcc]
    if config.deltas:
        # Frame-to-frame change of each coefficient (width 3 works even
        # for very short recordings).
        matrices.append(librosa.feature.delta(mfcc, width=3))

    parts = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        for matrix in matrices:
            segment = matrix[:, start:end]

            # Mean and std of each coefficient over the segment's frames,
            # paired per coefficient to match feature_names():
            # [mean_0, std_0, mean_1, std_1, ...]
            summary = np.stack(
                [segment.mean(axis=1), segment.std(axis=1)],
                axis=1,
            )
            parts.append(summary.ravel())

    return np.concatenate(parts).astype(np.float32)


def extract_mfcc(
    file_path: str | Path | BinaryIO,
    config: FeatureConfig = FeatureConfig(),
) -> np.ndarray:
    """
    Load one recording and extract its MFCC feature vector.

    With the default config this returns the original 26 features:
    mean and standard deviation of 13 MFCC coefficients.
    """

    audio, sr = preprocess_audio(file_path, trim_silence=True)
    return compute_features(audio, sr, config)


def parse_filename(file_path: Path) -> str:
    """
    Return the speaker ID from {speaker_id}_{word}_{number}.wav.

    The word portion can contain underscores, e.g. yes_bart.
    """

    parts = file_path.stem.split("_")

    if len(parts) < 4 or parts[0] != "speaker" or not all(parts):
        raise ValueError(f"Invalid filename: {file_path.name}")

    return "_".join(parts[:2])


def list_recordings() -> list[tuple[Path, str]]:
    """
    Return (file_path, label) for every WAV file in data/raw.
    """

    recordings = []

    for label in LABELS:
        folder = RAW_DIR / label

        if not folder.exists():
            print(f"Skipping missing folder: {folder}")
            continue

        for file_path in sorted(folder.glob("*.wav")):
            recordings.append((file_path, label))

    return recordings


def find_duplicates(
    recordings: list[tuple[Path, str]],
    min_correlation: float = 0.95,
) -> set[Path]:
    """
    Return recordings that copy an earlier one of the same speaker and label.

    A copy has the same number of samples and a waveform correlation above
    min_correlation: the same take with its volume changed or noise added.
    The dataset holds many such copies (about 50 per word for speaker_001);
    training on them teaches the models one take instead of the word, and
    makes that speaker count for more than the others.
    """

    kept: dict[tuple, list[np.ndarray]] = {}
    duplicates = set()

    for file_path, label in recordings:
        audio, _ = sf.read(file_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        key = (parse_filename(file_path), label, len(audio))
        group = kept.setdefault(key, [])

        if any(np.corrcoef(audio, other)[0, 1] > min_correlation for other in group):
            duplicates.add(file_path)
        else:
            group.append(audio)

    return duplicates


def extract_feature_table(
    config: FeatureConfig = FeatureConfig(),
    verbose: bool = True,
    drop_duplicates: bool = False,
) -> pd.DataFrame:
    """
    Extract features from all recordings in data/raw.

    Returns one row per recording with the columns filename, speaker_id,
    label, then one column per feature (see feature_names()).
    With drop_duplicates, copies found by find_duplicates() are skipped.
    """

    names = feature_names(config)
    records = []

    recordings = list_recordings()
    if drop_duplicates:
        duplicates = find_duplicates(recordings)
        recordings = [r for r in recordings if r[0] not in duplicates]
        print(f"Skipping {len(duplicates)} duplicated recordings "
              f"(same take with volume or noise changed).")

    for file_path, label in recordings:
        try:
            speaker_id = parse_filename(file_path)
            features = extract_mfcc(file_path, config)

            record = {
                "filename": file_path.name,
                "speaker_id": speaker_id,
                "label": label,
            }
            record.update(zip(names, features.tolist()))

            records.append(record)

            if verbose:
                print(f"Extracted: {label}/{file_path.name}")

        except Exception as error:
            print(f"Failed: {file_path.name} - {error}")

    if not records:
        raise RuntimeError("No valid recordings found.")

    return pd.DataFrame(records)


def normalize_by_speaker(
    df: pd.DataFrame,
    names: list[str],
) -> pd.DataFrame:
    """
    Standardize every feature within each speaker (z-score per speaker).

    This removes differences in voice, microphone and loudness between
    speakers, which is the main reason accuracy drops on a new speaker.
    Only the speaker's own recordings are used, never the labels, so it
    is also valid for a test speaker. In a real app the new speaker
    records a few calibration words first to get their mean and std.
    """

    out = df.copy()
    grouped = out.groupby("speaker_id")[names]
    mean = grouped.transform("mean")
    std = grouped.transform("std", ddof=0).replace(0, 1).fillna(1)
    out[names] = (out[names] - mean) / std
    return out


def build_feature_dataset(
    config: FeatureConfig = FeatureConfig(),
    output_path: Path = OUTPUT_PATH,
) -> pd.DataFrame:
    """
    Extract MFCC features from all recordings and save to CSV.
    """

    names = feature_names(config)
    df = extract_feature_table(config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(
        f"\nSaved {len(df)} recordings x {len(names)} features "
        f"to: {output_path}"
    )

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Extract MFCC features to a CSV file."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="baseline",
        help="Feature set to extract (default: baseline).",
    )
    args = parser.parse_args()

    if args.preset == "baseline":
        output_path = OUTPUT_PATH
    else:
        output_path = PROCESSED_DIR / f"mfcc_features_{args.preset}.csv"

    build_feature_dataset(PRESETS[args.preset], output_path)


if __name__ == "__main__":
    main()
