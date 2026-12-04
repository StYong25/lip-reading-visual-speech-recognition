# GRID VSR Pipeline

This workspace contains a CPU-only sentence-level visual speech recognition pipeline built on the GRID Corpus. It also includes a browser demo with asynchronous upload, mouth-ROI preview, recognition status, and transcript export.

## Pipeline Overview

- `scripts/data-parser.py` builds the speaker-aware manifest from GRID `.mpg` videos and `.align` files.
- `scripts/mediapipe_preprocess.py` extracts stable mouth ROIs from MediaPipe facial landmarks, converts frames to grayscale, resizes to `64x64`, and saves fixed-length normalized tensors.
- `scripts/yolo_preprocess.py` remains available as the older YOLO-assisted preprocessing baseline.
- `scripts/grid_augmentation.py` creates synthetic blur, dimming, and Gaussian-noise variants from processed tensors.
- `scripts/trim_mediapipe_silence.py` removes leading/trailing silence with GRID alignment timestamps.
- `scripts/vsr_model.py` defines the spatial CNN, motion convolution, bidirectional GRU, and six position-aware attention heads.
- `scripts/train_vsr.py` trains with weighted multi-head loss, online augmentation, balanced checkpoint selection, and per-token metrics.
- `scripts/vsr_experiments.py` runs the three evaluation boundaries from the project spec.

## Data Layout

- Raw GRID data: `dataset/raw/<speaker>/video/mpg_6000/*.mpg`
- Align files: `dataset/raw/<speaker>/align/*.align`
- MediaPipe tensors: `dataset/processed_mediapipe_p25/<split>/<speaker>/*.npy`
- Silence-trimmed tensors: `dataset/processed_mediapipe_p25_trimmed/<split>/<speaker>/*.npy`
- Augmented tensors: `dataset/augmented_mediapipe_p25_trimmed/<split>/<speaker>/*_{blur,dim,noise}.npy`
- Experiment outputs: `runs/vsr/` and `runs/experiments/`

## Experiment Modes

The experiment runner supports four modes:

- `baseline`: train on clean data and test on clean test data.
- `vulnerability`: evaluate the clean-trained model on the augmented test set.
- `robustness`: train with clean plus augmented training samples and test on augmented data.
- `all`: run baseline, vulnerability, and robustness in sequence.

## Typical Commands

```powershell
& c:\fyp\vsr_env\Scripts\python.exe c:\fyp\scripts\data-parser.py
& c:\fyp\vsr_env\Scripts\python.exe c:\fyp\scripts\yolo_preprocess.py
& c:\fyp\vsr_env\Scripts\python.exe c:\fyp\scripts\yolo_validation.py --split val --limit 1 --max-frames 5
& C:\fyp\vsr_env\Scripts\python.exe C:\fyp\scripts\mediapipe_preprocess.py --overwrite
& C:\fyp\vsr_env\Scripts\python.exe C:\fyp\scripts\trim_mediapipe_silence.py
& c:\fyp\vsr_env\Scripts\python.exe c:\fyp\scripts\grid_augmentation.py
& c:\fyp\vsr_env\Scripts\python.exe c:\fyp\scripts\preview_grid_augmentation.py --output c:\fyp\dataset\augmentation_preview.png
& C:\fyp\vsr_env\Scripts\python.exe C:\fyp\scripts\train_vsr.py --epochs 30 --batch-size 2 --patience 6 --no-online-augmentation --label-smoothing 0 --weight-decay 0
& c:\fyp\vsr_env\Scripts\python.exe c:\fyp\scripts\vsr_experiments.py --mode all --epochs 1 --batch-size 2 --sample-limit 1
& c:\fyp\vsr_env\Scripts\python.exe c:\fyp\scripts\vsr_experiments.py --mode all --epochs 10 --batch-size 4
& C:\fyp\vsr_env\Scripts\python.exe C:\fyp\scripts\vsr_experiments.py --mode vulnerability --baseline-checkpoint C:\fyp\runs\vsr\20260824_025043\best_balanced_accuracy.pt --output-dir C:\fyp\runs\experiments_trained
& C:\fyp\vsr_env\Scripts\python.exe C:\fyp\scripts\vsr_experiments.py --mode robustness --resume C:\fyp\runs\experiments_trained\robustness\last.pt --epochs 30 --batch-size 2 --patience 6
& C:\fyp\vsr_env\Scripts\python.exe C:\fyp\scripts\vsr_experiments.py --mode robustness --init-checkpoint C:\fyp\runs\vsr\20260824_025043\best_balanced_accuracy.pt --output-dir C:\fyp\runs\experiments_fixed --epochs 30 --batch-size 2 --lr 1e-4 --weight-decay 1e-4 --label-smoothing 0.05 --patience 8
```

`--resume` is available only in robustness mode. It continues at the epoch after
the checkpoint while restoring the model, optimizer, learning-rate scheduler,
best validation metrics, and early-stopping state.

For a new robustness experiment, `--init-checkpoint` loads only learned model
weights into a fresh output directory. Robustness training uses equal aggregate
sampling of clean and augmented examples, monitors augmented validation data,
and selects `best_joint_accuracy.pt` using the mean of word, balanced-token, and
sentence accuracy. Clean validation metrics are retained in each history row to
detect regressions.

Generate pandas comparison tables and a PNG chart from an experiment output directory:

```powershell
& C:\fyp\vsr_env\Scripts\python.exe -m pip install pandas matplotlib
& C:\fyp\vsr_env\Scripts\python.exe C:\fyp\scripts\plot_vsr_experiment_results.py --results-dir C:\fyp\runs\experiments
```

The report is written under `runs/experiments/report`. For legacy metrics that do
not contain `word_accuracy`, the report records word accuracy as derived from
`1 - WER` and identifies that derivation in the CSV.

## Notes

- The pipeline is designed for offline batch processing only.
- New architecture changes invalidate older checkpoints; retrain from scratch.
- Establish a clean-learning baseline before enabling online or offline augmentation. Training aborts automatically when all heads collapse to constant class-prior predictions.
- `best_balanced_accuracy.pt` is the final evaluation checkpoint. It favors improvement across all six word positions instead of only easy categories.
- The current YOLO weights are COCO-based, so the preprocessing scripts derive a mouth ROI from the lower face when a mouth-specific class is not available.
- The experiment scripts are CPU-only and validated with small smoke tests in this workspace.
