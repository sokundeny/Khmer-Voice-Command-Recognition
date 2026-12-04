# Khmer Voice Command Recognition

A Khmer-language voice command classification project comparing **classical machine learning** and **quantum machine learning** approaches.

The project aims to recognize four basic Khmer voice commands using audio feature extraction and two classification models: a classical **SVM** and a quantum **VQC**.

## 1. Project Overview

This project investigates how classical and quantum machine learning models perform on a limited-vocabulary Khmer speech recognition task.

### Supported Commands

| Class | Khmer Word | Meaning |
|---|---|---|
| YES | បាទ, ចាស | Yes |
| NO | ទេ | No |
| GO | ទៅ | Go |
| STOP | ឈប់ | Stop |

There are **four classification classes** and **five spoken words**, since both បាទ and ចាស belong to the YES class.

### Objectives

- Build a Khmer voice command dataset with recordings from multiple speakers.
- Preprocess audio and extract Mel-Frequency Cepstral Coefficients (MFCCs).
- Train a classical Support Vector Machine (SVM) baseline.
- Implement a Variational Quantum Classifier (VQC).
- Compare classification performance and robustness of the two models.

## 2. Project Structure

```text
khmer-voice-recognition/
├── data/
│   ├── raw/                    # Downloaded Hugging Face dataset
│   └── processed/              # Extracted and reduced features
├── scripts/
│   └── download_dataset.py
├── src/
│   ├── preprocess.py
│   ├── features.py             # MFCC features + per-speaker normalization
│   ├── reduce.py               # LDA (default) or PCA reduction to qubit-sized features
│   ├── train_svm.py            # Classical SVM baseline
│   ├── train_vqc.py            # Variational Quantum Classifier
│   └── compare.py              # Leave-one-speaker-out SVM vs VQC
├── notebooks/
│   └── exploration.ipynb       # Exploratory data analysis
├── models/                     # Saved trained models
├── results/                    # Evaluation outputs
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
└── README.md
```

The audio dataset is maintained separately on Hugging Face. Downloaded data, generated features, and trained model files should not be committed to GitHub.

## 3. Requirements

- Python 3.11
- [uv](https://docs.astral.sh/uv/) — Python package and project manager
- Git
- Hugging Face account with access to the dataset

## 4. Installation and Setup

### Step 1 — Clone the Repository

```bash
git clone https://github.com/YOUR_GITHUB_ORG/khmer-voice-recognition.git
cd khmer-voice-recognition
```

Replace `YOUR_GITHUB_ORG` with the actual GitHub organization or username.

### Step 2 — Install uv

**Windows (PowerShell):**

```powershell
winget install --id astral-sh.uv -e
```

**macOS / Linux:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart your terminal if necessary and verify:

```bash
uv --version
```

### Step 3 — Install Project Dependencies

```bash
uv sync
```

This command automatically:

- Uses the project's configured Python version.
- Creates a local `.venv/` virtual environment.
- Installs the dependencies from `pyproject.toml` and `uv.lock`.

You do not need to activate the virtual environment manually when running commands through `uv run`.

## 5. Dataset

The dataset is hosted on Hugging Face:

**[Khmer Voice Commands Dataset](https://huggingface.co/datasets/school-project/khmer-voice-commands)**

It contains WAV recordings organized into four class folders:

```text
yes/
no/
go/
stop/
```

Recordings use the filename convention:

`{speaker_id}_{word}_{recording_number}.wav`

For recording requirements and contribution instructions, refer to the README in the Hugging Face dataset repository.

### Step 1 — Authenticate with Hugging Face

For a private dataset, authenticate with a token that has read access:

```bash
uv run hf auth login
```

### Step 2 — Download the Dataset

```bash
uv run python scripts/download_dataset.py
```

The script downloads the dataset into `data/raw/`.

Expected local structure:

```text
data/raw/
├── yes/
│   ├── speaker_001_bat_001.wav
│   └── speaker_001_chas_001.wav
├── no/
├── go/
├── stop/
└── README.md
```

The downloaded README is the Hugging Face dataset card.

**Note:** `data/raw/` is created automatically by the download process. You do not need to create it manually.

Run the same command again whenever you need to retrieve new recordings contributed by teammates.

## 6. Dataset Contribution

Team members can contribute new voice recordings to the Hugging Face dataset.

The contribution workflow is:

1. Obtain a unique speaker ID and write access to the Hugging Face dataset.
2. Download the latest dataset using `scripts/download_dataset.py`.
3. Add new WAV recordings to the correct folders inside `data/raw/`.
4. Upload the new recordings to Hugging Face.
5. Verify the contribution in **Files and versions**.

For example, from the project root:

```bash
uv run hf upload school-project/khmer-voice-commands ./data/raw . --repo-type dataset --commit-message "Add speaker_002 recordings"
```

This uploads the local dataset directory and creates a commit on Hugging Face automatically.

**Important:** Uploading the entire `data/raw/` directory may overwrite remote files if existing recordings have been modified locally. Contributors should avoid changing existing files and preferably upload only their own new recordings.

For detailed instructions, see the Hugging Face dataset README.

## 7. Machine Learning Pipeline

The processing pipeline is:

```text
Raw Khmer WAV recordings
          |
          v
Audio preprocessing
(resampling, silence trimming, normalization)
          |
          v
MFCC feature extraction
(+ per-speaker normalization)
          |
          v
Speaker-independent dataset splitting
          |
          v
Dimensionality reduction
(LDA -> 3 features, rescaled to [0, pi])
          |
          +-------------------+
          |                   |
          v                   v
     Classical SVM       Quantum VQC
          |                   |
          +---------+---------+
                    |
                    v
          Model evaluation
      (Accuracy, Precision,
        Recall, F1-score)
```

### Audio Preprocessing

Audio will be standardized to 16 kHz mono and processed to reduce inconsistencies between recordings.

### Feature Extraction

MFCCs are used to represent audio recordings numerically (`src/features.py`).

Base MFCC settings:

| Parameter | Value |
|---|---|
| Sample rate | 16,000 Hz |
| MFCC coefficients | 13 |
| Mel filters | 40 |
| FFT size | 400 samples (25 ms) |
| Hop length | 160 samples (10 ms) |
| Summary statistics | Mean and standard deviation |

Each MFCC matrix (13 coefficients × N frames) is summarized into a fixed-length vector. There are four feature sets:

| Preset | Description | Features |
|---|---|---|
| `baseline` | Mean and std of 13 MFCCs over the whole recording | 13 × 2 = 26 |
| `deltas` | `baseline` plus mean and std of the MFCC deltas | 13 × 4 = 52 |
| `segments4` | `baseline` computed separately for 4 equal time segments of the word | 13 × 2 × 4 = 104 |
| `segments3_deltas` | `deltas` computed separately for 3 time segments (start, middle, end); **default** | 13 × 4 × 3 = 156 |

Averaging over the whole recording loses the order of the sounds in a word. The other presets keep some of it; `segments3_deltas` worked best for every model in leave-one-speaker-out tests.

Features are then **normalized per speaker** (`features.normalize_by_speaker`): each speaker's features are centered and scaled using that speaker's own recordings. This removes much of the difference between voices and microphones, and is the main reason the models work on unseen speakers.

Extract a feature set to `data/processed/`:

```bash
uv run python -m src.features                        # baseline -> mfcc_features.csv
uv run python -m src.features --preset segments4     # -> mfcc_features_segments4.csv
```

### Dimensionality Reduction

The VQC takes one feature per qubit, so features are reduced before training (`src/reduce.py`):

```text
MFCC features (deltas, 52) -> per-speaker normalization -> shrinkage LDA (3) -> rescale to [0, pi]
```

LDA is the default because it keeps the directions that separate the four classes; PCA keeps the directions with the most variance, which mostly reflect speaker differences. With PCA-4 the VQC reached only 42% on an unseen speaker, against 72% with LDA-3. The final rescaling turns each value into a rotation angle for `Ry(x)` angle encoding.

```bash
uv run python -m src.reduce                                  # deltas, LDA, 3 components
uv run python -m src.reduce --test-speaker speaker_004       # choose the held-out speaker
uv run python -m src.reduce --method pca --components 4      # PCA instead of LDA
```

This creates:

- `models/reducer.joblib`: the fitted transform and the feature settings it expects.
- `data/processed/features_lda3.csv`: reduced features with a `split` column (`train` / `test`).

The transform is fitted on the training recordings only. In training scripts:

```python
from src.reduce import load_reduced_features

X_train, X_test, y_train, y_test = load_reduced_features()
```

For a single recording (for example in the web app, or to measure inference time):

```python
from src.reduce import load_reducer, transform_audio

reducer = load_reducer()
x = transform_audio("recording.wav", reducer)  # 3 angles in [0, pi]
```

The first call takes a few seconds while librosa compiles; later calls take about 10 ms. Run one call to warm up before measuring inference time.

### Dataset Splitting

`src/reduce.py` holds out 20% of the data for testing. With two or more speakers, whole speakers are held out so that no speaker appears in both training and testing. With only one speaker, recordings are split at random with the same class balance in both sets.

All models should use the split from `load_reduced_features()` so results are comparable. For validation (for example, tuning the SVM's `C`), use cross-validation on the training set only and keep the test set for the final comparison.

## 8. Models

### Support Vector Machine (SVM)

`src/train_svm.py` trains a scikit-learn SVM and reports test-speaker and leave-one-speaker-out accuracy. It has two input modes:

- `--inputs lda` (default): the reducer's 3 LDA values, the same inputs, split and speaker normalization as the VQC (run `src.reduce` first). RBF kernel, `gamma=0.1`, `C=10`. Saves `models/svm_lda3.joblib` and `results/svm_report_lda3.txt`. **The web demo serves this model.**
- `--inputs features`: all 156 MFCC features, tuned with speaker-grouped cross-validation. Saves `models/svm_model.joblib` and `results/svm_report.txt`.

```bash
uv run python -m src.train_svm                                            # LDA inputs
uv run python -m src.train_svm --inputs features --test-speaker speaker_004
```

Why the demo uses the LDA inputs: speaker normalization needs the speaker's own mean and std, which a new voice (an upload in the web demo) does not have. With the training speakers' average instead, the 156-feature SVM drops to 0.48 mean accuracy (0.20 on `speaker_004`, where it answers "no" to everything), while the LDA SVM keeps 0.63. Estimating the statistics from only 4 recordings (one per word) does not help the 156-feature SVM (0.45), because 4 recordings are too few for 156 means and stds.

### Variational Quantum Classifier (VQC)

`src/train_vqc.py` trains a 3-qubit circuit: `Ry(x)` angle encoding + `RealAmplitudes(reps=5)`, optimized with COBYLA (1000 iterations) on a statevector simulator. It also reports accuracy on a noisy simulator, with and without readout error mitigation.

```bash
uv run python -m src.train_vqc
```

#### Fidelity loss + Quantum Natural Gradient

`src/qng.py` trains the same circuit with a **fidelity-based loss** and the **Quantum Natural Gradient** (QNG):

- **Fidelity loss:** `L = 1 - mean_n <psi(x_n)| Pi_y |psi(x_n)>`, the infidelity between the circuit's state and the subspace of the true class (bitstrings with index mod 4 = class, the same readout rule as the VQC).
- **Gradient:** exact parameter-shift rule, `dF/dθk = [F(θ + π/2 ek) - F(θ - π/2 ek)] / 2`.
- **QNG update:** `θ ← θ - lr (g + reg I)^-1 ∇L`, where `g = QFI / 4` is the Fubini-Study metric of the circuit state, averaged over the training inputs.

```bash
uv run python -m src.train_vqc --optimizer qng --loss fidelity     # -> models/vqc_model_lda3_qng_fidelity.joblib
uv run python -m src.train_vqc --optimizer gd  --loss fidelity --lr 2.0   # plain gradient descent, for comparison
uv run python -m src.qng                                            # check: metric vs Qiskit QFI, gradients vs finite differences
```

Other setups save under their own suffix, so `vqc_model_lda3.joblib` (COBYLA, cross-entropy; served by the web demo) is kept. Training simulates the circuit exactly (statevector), so a QNG run takes about 10 s instead of about 3 minutes for COBYLA.

### Comparing all models

`src/compare.py` trains every model once per speaker, holding that speaker out, and writes `results/comparison.txt`. The `SVM (3 LDA inputs)` row gets exactly the same 3 inputs as the VQC.

```bash
uv run python -m src.compare             # takes several minutes because of the VQC
uv run python -m src.compare --skip-vqc  # SVMs only
```

It reports accuracy twice: **calibrated** (the test speaker normalized with their own statistics) and **without calibration** (normalized with the training speakers' average, as for a new voice).

### Web demo

`web/` serves a page that classifies a recording with the SVM and the VQC side by side. Train first (`src.reduce`, `src.train_svm`, `src.train_vqc`), then:

```bash
uv run python -m web.server   # http://127.0.0.1:8000
```

The first start extracts features for every recording (about a minute) and caches them in `models/web_feature_cache.joblib`; the cache rebuilds itself when the recordings change or the file is unreadable. Sample clips come from the held-out speaker and are calibrated; uploaded clips are not, so expect lower accuracy on them (see the "without calibration" results below).

## 9. Evaluation

Models are compared using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Performance under background noise

Experiments use consistent data splits to support fair comparisons.

### Current results

Dataset: 5 speakers (`speaker_001`, `003`, `004`, `005`, `006`), 377 recordings after removing 198 duplicated takes of `speaker_001`.

Models served by the web demo: test speaker `speaker_004` (50 recordings), trained on the other 4 (`results/svm_report_lda3.txt`, `results/vqc_report_lda3.txt`):

| Model | Inputs | Calibrated | Without calibration |
|---|---|---|---|
| SVM | 3 LDA values | 0.80 | 0.64 |
| VQC (3 qubits) | 3 LDA values | 0.70 (0.68 on the noisy simulator) | 0.66 |

Leave-one-speaker-out mean accuracy over all 5 speakers (`results/comparison.txt`):

| Model | Calibrated | Without calibration |
|---|---|---|
| SVM (3 LDA inputs) | 0.75 | 0.63 |
| VQC (3 qubits) | 0.74 | 0.58 |
| SVM (all 156 features) | 0.72 | 0.48 |

Per speaker, accuracy ranges from about 0.56 (`speaker_005`) to 0.90 (`speaker_001`). With 25–50 test recordings per speaker, differences of a few points are noise. The VQC is also sensitive to its random starting weights: the same settings scored 0.80 on `speaker_004` in the comparison and 0.70 in the served model.

## 10. Development Commands

Install or synchronize dependencies:

```bash
uv sync
```

Add a dependency:

```bash
uv add package-name
```

Run a Python script:

```bash
uv run python path/to/script.py
```

Download the latest dataset:

```bash
uv run python scripts/download_dataset.py
```

When dependencies change, commit both `pyproject.toml` and `uv.lock`.

## 11. Team Collaboration

- **Hugging Face:** Shared audio dataset and recording contributions
- **GitHub:** Source code, experiments, documentation, and collaboration
- **uv:** Python dependency and environment management

All contributors should follow the repository structure and keep generated datasets and model artifacts outside Git version control.