"""
Offline GRID preprocessing pipeline.

Reads the CSV manifest produced by data-parser.py, decodes each video at a
fixed sampling rate, extracts a mouth ROI using YOLO mouth-class detection
with a CPU-safe fallback, converts frames to grayscale, resizes to 64x64,
normalizes to [0, 1], and writes one tensor file per video.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT_DIR / "dataset" / "raw" / "grid_manifest.csv"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "dataset" / "processed"
DEFAULT_WEIGHTS = ROOT_DIR / "yolov8n.pt"


MOUTH_LABELS = {"mouth", "mouth_open", "mouth_roi", "lip", "lips"}


def read_manifest(manifest_path):
    with open(manifest_path, "r", newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def load_yolo_model(weights_path):
    return YOLO(str(weights_path))


def clamp(value, low, high):
    return max(low, min(high, value))


def crop_bbox(frame, box_xyxy):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(float(v)) for v in box_xyxy]

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0, 3), dtype=frame.dtype)

    return frame[y1:y2, x1:x2]


def mouth_roi_from_person_box(frame, box_xyxy):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    box_width = max(x2 - x1, 1.0)
    box_height = max(y2 - y1, 1.0)

    mouth_x1 = int(clamp(x1 + 0.20 * box_width, 0, width - 1))
    mouth_x2 = int(clamp(x2 - 0.20 * box_width, mouth_x1 + 1, width))
    mouth_y1 = int(clamp(y1 + 0.55 * box_height, 0, height - 1))
    mouth_y2 = int(clamp(y1 + 0.95 * box_height, mouth_y1 + 1, height))

    return frame[mouth_y1:mouth_y2, mouth_x1:mouth_x2]


def fallback_roi(frame):
    height, width = frame.shape[:2]
    crop_width = max(int(width * 0.42), 1)
    crop_height = max(int(height * 0.28), 1)
    x1 = max((width - crop_width) // 2, 0)
    y1 = max(int(height * 0.58), 0)
    x2 = min(x1 + crop_width, width)
    y2 = min(y1 + crop_height, height)
    return frame[y1:y2, x1:x2]


def detect_mouth_roi(frame, model, imgsz=320, mouth_labels=MOUTH_LABELS):
    results = model.predict(frame, device="cpu", imgsz=imgsz, verbose=False)
    if not results:
        return fallback_roi(frame)

    result = results[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return fallback_roi(frame)

    names = getattr(result, "names", {})
    best_box = None
    best_conf = -1.0
    best_person_box = None
    best_person_conf = -1.0

    for index in range(len(boxes)):
        cls_id = int(boxes.cls[index].item()) if boxes.cls is not None else -1
        conf = float(boxes.conf[index].item()) if boxes.conf is not None else 0.0
        label = names.get(cls_id, "") if isinstance(names, dict) else ""

        if label == "person" and conf > best_person_conf:
            best_person_conf = conf
            best_person_box = boxes.xyxy[index].tolist()

        if label in mouth_labels and conf > best_conf:
            best_conf = conf
            best_box = boxes.xyxy[index].tolist()

    if best_box is None and best_person_box is None:
        return fallback_roi(frame)

    if best_box is None and best_person_box is not None:
        roi = mouth_roi_from_person_box(frame, best_person_box)
        return roi if roi.size != 0 else fallback_roi(frame)

    roi = crop_bbox(frame, best_box)
    if roi.size == 0:
        return fallback_roi(frame)

    return roi


def preprocess_video(video_path, model, target_fps=25, imgsz=320, output_size=(64, 64)):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = capture.get(cv2.CAP_PROP_FPS) or target_fps
    frame_stride = max(int(round(source_fps / target_fps)), 1)

    frames = []
    frame_index = 0

    while True:
        success, frame = capture.read()
        if not success:
            break

        if frame_index % frame_stride == 0:
            roi = detect_mouth_roi(frame, model, imgsz=imgsz)
            if roi.size == 0:
                roi = fallback_roi(frame)
            if roi.size == 0:
                frame_index += 1
                continue

            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, output_size, interpolation=cv2.INTER_AREA)
            normalized = resized.astype(np.float32) / 255.0
            normalized = normalized[np.newaxis, :, :]  # [1, 64, 64]
            frames.append(normalized)

        frame_index += 1

    capture.release()

    if not frames:
        return None

    return np.stack(frames, axis=0)


def output_paths(output_dir, row):
    speaker_id = row["speaker_id"]
    split = row["split"]
    video_name = Path(row["video_path"]).stem
    stem = f"{speaker_id}_{video_name}"

    split_dir = Path(output_dir) / split / speaker_id
    split_dir.mkdir(parents=True, exist_ok=True)

    tensor_path = split_dir / f"{stem}.npy"
    meta_path = split_dir / f"{stem}.json"
    return tensor_path, meta_path


def process_manifest(
    manifest_path=DEFAULT_MANIFEST,
    output_dir=DEFAULT_OUTPUT_DIR,
    weights_path=DEFAULT_WEIGHTS,
    limit=None,
    target_fps=25,
    imgsz=320,
):
    model = load_yolo_model(weights_path)
    processed = 0
    skipped = 0

    for row_index, row in enumerate(read_manifest(manifest_path), start=1):
        if limit is not None and processed >= limit:
            break

        video_path = Path(row["video_path"])
        tensor_path, meta_path = output_paths(output_dir, row)

        try:
            frames = preprocess_video(video_path, model, target_fps=target_fps, imgsz=imgsz)
        except Exception as exc:
            skipped += 1
            print(f"[{row_index}] skipped {video_path}: {exc}")
            continue

        if frames is None:
            skipped += 1
            print(f"[{row_index}] skipped {video_path}: no usable frames")
            continue

        np.save(tensor_path, frames)

        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "video_path": str(video_path),
                    "align_path": row["align_path"],
                    "speaker_id": row["speaker_id"],
                    "split": row["split"],
                    "tokens_json": row["tokens_json"],
                    "shape": list(frames.shape),
                    "dtype": str(frames.dtype),
                    "mouth_labels": sorted(MOUTH_LABELS),
                },
                handle,
                indent=2,
            )

        processed += 1
        print(f"[{row_index}] wrote {tensor_path} with shape {frames.shape}")

    print(f"Processed {processed} videos, skipped {skipped}.")
    return processed, skipped


def parse_args():
    parser = argparse.ArgumentParser(description="Offline GRID preprocessing with YOLO-assisted mouth ROI extraction.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to grid_manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for processed tensors")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="YOLO weights file")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for quick smoke tests")
    parser.add_argument("--target-fps", type=int, default=25, help="Frame sampling rate")
    parser.add_argument("--imgsz", type=int, default=320, help="YOLO inference image size")
    return parser.parse_args()


def main():
    args = parse_args()
    process_manifest(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        weights_path=args.weights,
        limit=args.limit,
        target_fps=args.target_fps,
        imgsz=args.imgsz,
    )


if __name__ == "__main__":
    main()