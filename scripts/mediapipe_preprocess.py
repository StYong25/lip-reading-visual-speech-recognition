"""MediaPipe Face Landmarker preprocessing for the GRID VSR dataset.

The pipeline detects lip landmarks on sampled video frames, builds a square
mouth crop, interpolates missed detections, smooths crop movement over time,
converts the crops to normalized 64x64 grayscale tensors, and optionally
resamples each video to a fixed sequence length.
"""

import argparse
import csv
import json
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT_DIR / "dataset" / "raw" / "grid_manifest.csv"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "dataset" / "processed_mediapipe_p25"
DEFAULT_PREVIEW_DIR = ROOT_DIR / "dataset" / "mediapipe_previews"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "mediapipe" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def read_manifest(manifest_path):
    with open(manifest_path, "r", newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def lip_landmark_indices():
    connections = mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS
    return sorted({index for connection in connections for index in (connection.start, connection.end)})


LIP_LANDMARK_INDICES = lip_landmark_indices()


def download_face_landmarker_model(model_path=DEFAULT_MODEL_PATH):
    model_path = Path(model_path)
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = model_path.with_suffix(model_path.suffix + ".download")
    print(f"Downloading MediaPipe Face Landmarker model to {model_path} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, temporary_path)
        temporary_path.replace(model_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return model_path


def create_face_landmarker(
    model_path,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found: {model_path}. "
            "Run this script once with --download-model."
        )

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=min_face_detection_confidence,
        min_face_presence_confidence=min_face_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def clamp_square_box(box, frame_shape):
    frame_height, frame_width = frame_shape[:2]
    x1, y1, x2, y2 = [float(value) for value in box]
    side = min(max(x2 - x1, y2 - y1, 2.0), float(frame_width), float(frame_height))
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    left = center_x - side / 2.0
    top = center_y - side / 2.0
    left = min(max(left, 0.0), frame_width - side)
    top = min(max(top, 0.0), frame_height - side)

    left = int(round(left))
    top = int(round(top))
    right = min(int(round(left + side)), frame_width)
    bottom = min(int(round(top + side)), frame_height)
    return np.array([left, top, right, bottom], dtype=np.int32)


def landmarks_to_mouth_box(landmarks, frame_shape, padding=0.35):
    frame_height, frame_width = frame_shape[:2]
    points = np.array(
        [
            [landmarks[index].x * frame_width, landmarks[index].y * frame_height]
            for index in LIP_LANDMARK_INDICES
        ],
        dtype=np.float32,
    )
    points[:, 0] = np.clip(points[:, 0], 0, frame_width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, frame_height - 1)

    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = (minimum + maximum) / 2.0
    lip_width, lip_height = maximum - minimum
    side = max(float(lip_width), float(lip_height), 2.0) * (1.0 + 2.0 * padding)
    box = [
        center[0] - side / 2.0,
        center[1] - side / 2.0,
        center[0] + side / 2.0,
        center[1] + side / 2.0,
    ]
    return clamp_square_box(box, frame_shape)


def detect_mouth_box(frame, landmarker, timestamp_ms, padding=0.35):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = landmarker.detect_for_video(image, timestamp_ms)
    if not result.face_landmarks:
        return None
    return landmarks_to_mouth_box(result.face_landmarks[0], frame.shape, padding=padding)


def interpolate_missing_boxes(boxes):
    valid_indices = [index for index, box in enumerate(boxes) if box is not None]
    if not valid_indices:
        raise ValueError("MediaPipe did not detect a face in any sampled frame")

    frame_indices = np.arange(len(boxes), dtype=np.float32)
    valid_boxes = np.stack([boxes[index] for index in valid_indices]).astype(np.float32)
    interpolated = np.empty((len(boxes), 4), dtype=np.float32)
    for coordinate in range(4):
        interpolated[:, coordinate] = np.interp(
            frame_indices,
            np.asarray(valid_indices, dtype=np.float32),
            valid_boxes[:, coordinate],
        )
    return interpolated


def smooth_boxes(boxes, window_size=5):
    boxes = np.asarray(boxes, dtype=np.float32)
    if window_size <= 1 or len(boxes) <= 1:
        return boxes
    if window_size % 2 == 0:
        raise ValueError("smoothing window must be an odd number")

    radius = window_size // 2
    padded = np.pad(boxes, ((radius, radius), (0, 0)), mode="edge")
    kernel = np.ones(window_size, dtype=np.float32) / window_size
    return np.stack(
        [np.convolve(padded[:, coordinate], kernel, mode="valid") for coordinate in range(4)],
        axis=1,
    )


def crop_and_normalize(frame, box, output_size=(64, 64), clahe_clip=0.0):
    x1, y1, x2, y2 = clamp_square_box(box, frame.shape)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        raise ValueError(f"empty mouth crop for box {(x1, y1, x2, y2)}")

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if clahe_clip > 0:
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(4, 4))
        gray = clahe.apply(gray)
    interpolation = cv2.INTER_AREA if gray.shape[0] >= output_size[1] else cv2.INTER_CUBIC
    resized = cv2.resize(gray, output_size, interpolation=interpolation)
    return resized.astype(np.float32) / 255.0


def resample_sequence(sequence, target_length):
    if target_length is None or len(sequence) == target_length:
        return sequence
    if target_length < 1:
        raise ValueError("sequence length must be at least 1")
    indices = np.linspace(0, len(sequence) - 1, target_length)
    indices = np.clip(np.rint(indices).astype(np.int64), 0, len(sequence) - 1)
    return sequence[indices]


def read_sampled_frames(video_path, target_fps):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = float(target_fps)
    sampling_step = max(source_fps / target_fps, 1.0)

    frames = []
    source_index = 0
    next_sample_index = 0.0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if source_index + 1e-6 >= next_sample_index:
                frames.append(frame)
                next_sample_index += sampling_step
            source_index += 1
    finally:
        capture.release()
    return frames, source_fps


def preprocess_video(
    video_path,
    landmarker,
    target_fps=25,
    output_size=(64, 64),
    sequence_length=None,
    min_frames=40,
    min_detection_rate=0.8,
    mouth_padding=0.25,
    smoothing_window=5,
    clahe_clip=0.0,
):
    sampled_frames, source_fps = read_sampled_frames(video_path, target_fps)
    if len(sampled_frames) < min_frames:
        raise ValueError(
            f"only {len(sampled_frames)} sampled frames; minimum required is {min_frames}"
        )

    boxes = []
    for index, frame in enumerate(sampled_frames):
        timestamp_ms = int(round(index * 1000.0 / target_fps))
        boxes.append(
            detect_mouth_box(
                frame,
                landmarker,
                timestamp_ms,
                padding=mouth_padding,
            )
        )

    detected_frames = sum(box is not None for box in boxes)
    detection_rate = detected_frames / len(boxes)
    if detection_rate < min_detection_rate:
        raise ValueError(
            f"lip landmarks detected in only {detected_frames}/{len(boxes)} frames "
            f"({detection_rate:.1%}); minimum is {min_detection_rate:.1%}"
        )

    interpolated_boxes = interpolate_missing_boxes(boxes)
    stable_boxes = smooth_boxes(interpolated_boxes, smoothing_window)
    mouth_frames = np.stack(
        [
            crop_and_normalize(frame, box, output_size=output_size, clahe_clip=clahe_clip)
            for frame, box in zip(sampled_frames, stable_boxes)
        ],
        axis=0,
    )
    mouth_frames = resample_sequence(mouth_frames, sequence_length)
    tensor = mouth_frames[:, np.newaxis, :, :].astype(np.float32, copy=False)
    diagnostics = {
        "source_fps": source_fps,
        "target_fps": target_fps,
        "sampled_frames": len(sampled_frames),
        "detected_frames": detected_frames,
        "interpolated_frames": len(sampled_frames) - detected_frames,
        "detection_rate": detection_rate,
        "sequence_length": int(tensor.shape[0]),
    }
    return tensor, diagnostics


def output_paths(output_dir, row):
    speaker_id = row["speaker_id"]
    split = row["split"]
    video_name = Path(row["video_path"]).stem
    stem = f"{speaker_id}_{video_name}"
    split_dir = Path(output_dir) / split / speaker_id
    split_dir.mkdir(parents=True, exist_ok=True)
    return split_dir / f"{stem}.npy", split_dir / f"{stem}.json"


def save_preview(tensor, preview_path, columns=8):
    frame_count = min(columns, len(tensor))
    indices = np.linspace(0, len(tensor) - 1, frame_count).round().astype(int)
    tiles = [(tensor[index, 0] * 255.0).clip(0, 255).astype(np.uint8) for index in indices]
    montage = np.concatenate(tiles, axis=1)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(preview_path), montage):
        raise RuntimeError(f"could not write preview: {preview_path}")


def process_manifest(
    manifest_path=DEFAULT_MANIFEST,
    output_dir=DEFAULT_OUTPUT_DIR,
    model_path=DEFAULT_MODEL_PATH,
    preview_dir=DEFAULT_PREVIEW_DIR,
    preview_limit=50,
    split=None,
    limit=None,
    target_fps=25,
    sequence_length=75,
    min_frames=40,
    min_detection_rate=0.8,
    mouth_padding=0.25,
    smoothing_window=5,
    clahe_clip=0.0,
    overwrite=False,
    confidence=0.5,
):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found: {model_path}. "
            "Run this script once with --download-model."
        )
    processed = 0
    skipped = 0
    existing = 0
    previews_written = 0

    for row_index, row in enumerate(read_manifest(manifest_path), start=1):
        if split is not None and row["split"] != split:
            continue
        if limit is not None and processed >= limit:
            break

        video_path = Path(row["video_path"])
        tensor_path, meta_path = output_paths(output_dir, row)
        if tensor_path.exists() and meta_path.exists() and not overwrite:
            existing += 1
            processed += 1
            continue

        try:
            with create_face_landmarker(
                model_path,
                min_face_detection_confidence=confidence,
                min_face_presence_confidence=confidence,
                min_tracking_confidence=confidence,
            ) as landmarker:
                tensor, diagnostics = preprocess_video(
                    video_path,
                    landmarker,
                    target_fps=target_fps,
                    sequence_length=sequence_length,
                    min_frames=min_frames,
                    min_detection_rate=min_detection_rate,
                    mouth_padding=mouth_padding,
                    smoothing_window=smoothing_window,
                    clahe_clip=clahe_clip,
                )
        except Exception as exc:
            skipped += 1
            print(f"[{row_index}] skipped {video_path}: {exc}")
            continue

        np.save(tensor_path, tensor)
        metadata = {
            "video_path": str(video_path),
            "align_path": row["align_path"],
            "speaker_id": row["speaker_id"],
            "split": row["split"],
            "tokens_json": row["tokens_json"],
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "extractor": "MediaPipe Face Landmarker",
            "model_path": str(model_path),
            "lip_landmark_indices": LIP_LANDMARK_INDICES,
            "mouth_padding": mouth_padding,
            "landmarker_confidence": confidence,
            "smoothing_window": smoothing_window,
            "clahe_clip": clahe_clip,
            **diagnostics,
        }
        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)

        if preview_dir is not None and previews_written < preview_limit:
            preview_path = Path(preview_dir) / row["split"] / row["speaker_id"] / f"{tensor_path.stem}.png"
            save_preview(tensor, preview_path)
            previews_written += 1

        processed += 1
        print(
            f"[{row_index}] wrote {tensor_path} shape={tensor.shape} "
            f"detection_rate={diagnostics['detection_rate']:.1%}"
        )

    print(
        f"Processed {processed} videos, skipped {skipped}, reused {existing}; "
        f"wrote {previews_written} previews."
    )
    return processed, skipped


def parse_args():
    parser = argparse.ArgumentParser(description="GRID mouth preprocessing with MediaPipe Face Landmarker.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--download-model", action="store_true", help="Download the official Face Landmarker model if missing")
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--preview-limit", type=int, default=50)
    parser.add_argument("--split", choices=["train", "val", "test"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--target-fps", type=int, default=25)
    parser.add_argument("--sequence-length", type=int, default=0, help="Output frames; 0 preserves the native sampled length")
    parser.add_argument("--min-frames", type=int, default=40)
    parser.add_argument("--min-detection-rate", type=float, default=0.8)
    parser.add_argument("--mouth-padding", type=float, default=0.25)
    parser.add_argument("--smoothing-window", type=int, default=5)
    parser.add_argument("--clahe-clip", type=float, default=0.0)
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args):
    if args.target_fps < 1:
        raise ValueError("--target-fps must be at least 1")
    if args.sequence_length < 0:
        raise ValueError("--sequence-length cannot be negative")
    if args.min_frames < 1:
        raise ValueError("--min-frames must be at least 1")
    if not 0.0 <= args.min_detection_rate <= 1.0:
        raise ValueError("--min-detection-rate must be between 0 and 1")
    if args.mouth_padding < 0:
        raise ValueError("--mouth-padding cannot be negative")
    if args.smoothing_window < 1 or args.smoothing_window % 2 == 0:
        raise ValueError("--smoothing-window must be a positive odd number")
    if not 0.0 <= args.confidence <= 1.0:
        raise ValueError("--confidence must be between 0 and 1")
    if args.preview_limit < 0:
        raise ValueError("--preview-limit cannot be negative")


def main():
    args = parse_args()
    validate_args(args)
    if args.download_model:
        download_face_landmarker_model(args.model)
    process_manifest(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        model_path=args.model,
        preview_dir=args.preview_dir,
        preview_limit=args.preview_limit,
        split=args.split,
        limit=args.limit,
        target_fps=args.target_fps,
        sequence_length=args.sequence_length or None,
        min_frames=args.min_frames,
        min_detection_rate=args.min_detection_rate,
        mouth_padding=args.mouth_padding,
        smoothing_window=args.smoothing_window,
        clahe_clip=args.clahe_clip,
        overwrite=args.overwrite,
        confidence=args.confidence,
    )


if __name__ == "__main__":
    main()
