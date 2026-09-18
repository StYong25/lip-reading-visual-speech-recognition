# VSR checkpoint evaluation reruns

## 1. Baseline checkpoint on clean test set

| Evaluation | Samples | Word accuracy | Balanced accuracy | Sentence accuracy | WER | CER | Inference/sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_clean | 2,382 | 71.34% | 69.84% | 18.93% | 28.66% | 17.36% | 238.93 ms |

## 2. Baseline checkpoint by degradation

| Evaluation | Samples | Word accuracy | Balanced accuracy | Sentence accuracy | WER | CER | Inference/sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_blur | 2,382 | 68.22% | 67.02% | 15.66% | 31.78% | 20.61% | 224.21 ms |
| baseline_dim | 2,382 | 18.17% | 15.34% | 0.00% | 81.83% | 59.54% | 218.42 ms |
| baseline_noise | 2,382 | 65.68% | 63.27% | 9.40% | 34.32% | 21.19% | 218.26 ms |

## 3. Robustness checkpoint on combined augmented test set

| Evaluation | Samples | Word accuracy | Balanced accuracy | Sentence accuracy | WER | CER | Inference/sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| robustness_augmented | 7,146 | 56.19% | 54.84% | 13.76% | 43.81% | 28.73% | 227.46 ms |

## 4. Robustness checkpoint on clean test set

| Evaluation | Samples | Word accuracy | Balanced accuracy | Sentence accuracy | WER | CER | Inference/sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| robustness_clean | 2,382 | 75.86% | 74.71% | 22.25% | 24.14% | 14.08% | 205.04 ms |

## Execution metadata

- Baseline checkpoint: `C:\fyp\runs\vsr\20260824_025043\best_balanced_accuracy.pt`
- Robustness checkpoint: `C:\fyp\runs\experiments_fixed\robustness\best_joint_accuracy.pt`
- Batch size: 8
- PyTorch CPU threads: 2
- Evaluation-only CNN chunk size: 128
- Split: held-out `test` only
- Label smoothing during evaluation: 0.0
