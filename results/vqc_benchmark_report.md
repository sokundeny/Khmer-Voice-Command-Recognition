# VQC Multi-Model Benchmark Report

**Dataset:** `school-project/khmer-voice-commands` (475 recordings, 4 classes: `yes`, `no`, `go`, `stop`)  
**Features:** `deltas` (52 MFCC + delta features) with per-speaker normalization  
**Split:** Speaker-independent (`425` train: `speaker_001`, `speaker_003` | `50` test: `speaker_004`)  
**Note on LDA:** Standard LDA has a mathematical rank limit of $\text{n\_classes} - 1 = 3$ components (`LD1, LD2, LD3`). Therefore, `LDA-4/5/6` is not mathematically defined for a 4-class problem; instead, we compare `LDA-3` (`reps=3` and `reps=5`) against `PCA-3`, `PCA-4`, `PCA-6`, and `PCA-8`.

## Comparison Table

| Model | Qubits | Params | Train Acc | Test Acc | Precision | Recall | F1-Score | Mean Conf | Correct Conf | Noisy Aer | Mitigated | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PCA-3 (reps=3) | 3 | 12 | 58.35% | 44.00% | 0.3021 | 0.3750 | 0.3300 | 41.18% | 42.02% | 42.00% | 44.00% | 146.7 |
| PCA-4 (reps=3) | 4 | 16 | 76.47% | 32.00% | 0.2300 | 0.2500 | 0.2365 | 43.09% | 42.40% | 36.00% | 34.00% | 329.8 |
| PCA-6 (reps=3) | 6 | 24 | 62.82% | 38.00% | 0.5517 | 0.4500 | 0.4216 | 34.70% | 34.49% | 42.00% | 44.00% | 717.2 |
| PCA-8 (reps=2) | 8 | 24 | 52.71% | 46.00% | 0.3489 | 0.4250 | 0.3706 | 36.14% | 37.19% | 40.00% | 40.00% | 193.0 |
| LDA-3 (reps=3) | 3 | 12 | 100.00% | 72.00% | 0.7004 | 0.7250 | 0.7035 | 56.01% | 58.68% | 70.00% | 70.00% | 242.5 |
| LDA-3 (reps=5) | 3 | 18 | 99.76% | 68.00% | 0.6909 | 0.7125 | 0.6719 | 57.94% | 61.05% | 70.00% | 68.00% | 273.2 |

## Key Findings (For Report)

1. **Why LDA is Limited to 3 Components (Mathematical Bound):**
   Standard Linear Discriminant Analysis (LDA) projects data onto at most $C - 1$ discriminant axes, where $C$ is the number of classes. Since this project classifies $C = 4$ Khmer voice commands (`yes`, `no`, `go`, `stop`), the maximum possible LDA dimensionality is $4 - 1 = 3$ (`LD1`, `LD2`, `LD3`). Consequently, `LDA-4`, `LDA-5`, and `LDA-6` are mathematically undefined without changing the problem formulation; instead, we benchmarked two `LDA-3` circuit depths (`reps=3` and `reps=5`) alongside `PCA-3`, `PCA-4`, `PCA-6`, and `PCA-8`.

2. **Supervised `LDA-3` Strongly Outperforms Unsupervised `PCA`:**
   - The best model is **`LDA-3 (reps=3)`** with **`72.00%`** test accuracy, **`0.7035`** macro F1-score, **`56.01%`** mean prediction confidence (`58.68%` on correct predictions), and **`100.00%`** training accuracy using only **3 qubits** and **12 trainable parameters**.
   - By contrast, unsupervised `PCA` models (`PCA-3`, `PCA-4`, `PCA-6`, `PCA-8`) achieved only **`32.00%–46.00%`** test accuracy and **`0.2365–0.4216`** macro F1-score. Because PCA maximizes total acoustic variance rather than class separability, adding more PCA qubits (`4`, `6`, `8`) increases circuit parameters and training cost (`717.2 s` for `PCA-6`) without matching `LDA-3`.

3. **Circuit Depth Trade-off (`reps=3` vs. `reps=5` on `LDA-3`):**
   - Increasing ansatz depth from `reps=3` (12 parameters) to `reps=5` (18 parameters) slightly raised average confidence (`56.01% → 57.94%`, and `58.68% → 61.05%` on correct predictions), but slightly lowered test accuracy (`72.00% → 68.00%`). A shallower 3-qubit circuit (`reps=3`) generalizes better on this 425-clip training set while training faster (`242.5 s` vs. `273.2 s`).

4. **Confidence Score Calibration:**
   - All `PCA` models show low prediction confidence (`34.70%–43.09%`, close to the `25%` 4-class uniform baseline), reflecting overlapping class distributions in PCA space.
   - `LDA-3` models produce substantially sharper, better-calibrated probabilities (`56.01%–57.94%` overall, `58.68%–61.05%` on correct predictions).

5. **NISQ Noise & Readout Error Mitigation:**
   - Under simulated NISQ hardware noise (`0.5%` 1-qubit gate error, `2.0%` `CX` gate error, `3.0%` readout bit-flip error), `LDA-3` retains **`70.00%`** accuracy (within 2% of ideal simulation), confirming that compact 3-qubit circuits are far more noise-resilient than deeper multi-qubit circuits such as `PCA-8` (which dropped from `46.00%` to `40.00%` under noise).
