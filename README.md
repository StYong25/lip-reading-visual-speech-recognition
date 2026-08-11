# GRID VSR Pipeline

This workspace contains an offline, CPU-only sentence-level visual speech recognition pipeline built on the GRID Corpus.

## Pipeline Overview

- `scripts/data-parser.py` builds the speaker-aware manifest from GRID `.mpg` videos and `.align` files.
- `scripts/yolo_preprocess.py` extracts mouth ROIs with YOLO-assisted CPU inference, converts frames to grayscale, resizes to `64x64`, and saves normalized tensors.
- `scripts/grid_augmentation.py` creates synthetic blur, dimming, and Gaussian-noise variants from processed tensors.
- `scripts/vsr_model.py` defines the lightweight depthwise-separable CNN plus stacked LSTM classifier.
- `scripts/train_vsr.py` trains and evaluates the clean-data model on CPU.
- `scripts/vsr_experiments.py` runs the three evaluation boundaries from the project spec.

## Data Layout

- Raw GRID data: `dataset/raw/<speaker>/video/mpg_6000/*.mpg`
- Align files: `dataset/raw/<speaker>/align/*.align`
- Processed tensors: `dataset/processed/<split>/<speaker>/*.npy`
- Augmented tensors: `dataset/augmented/<split>/<speaker>/*_{blur,dim,noise}.npy`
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
& c:\fyp\vsr_env\Scripts\python.exe c:\fyp\scripts\grid_augmentation.py
& c:\fyp\vsr_env\Scripts\python.exe c:\fyp\scripts\train_vsr.py --epochs 10 --batch-size 4
& c:\fyp\vsr_env\Scripts\python.exe c:\fyp\scripts\vsr_experiments.py --mode all --epochs 1 --batch-size 2 --sample-limit 1
& c:\fyp\vsr_env\Scripts\python.exe c:\fyp\scripts\vsr_experiments.py --mode all --epochs 10 --batch-size 4
```

## Notes

- The pipeline is designed for offline batch processing only.
- The current YOLO weights are COCO-based, so the preprocessing scripts derive a mouth ROI from the lower face when a mouth-specific class is not available.
- The experiment scripts are CPU-only and validated with small smoke tests in this workspace.