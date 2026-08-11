from pathlib import Path
import json
import cv2
import numpy as np
from ultralytics import YOLO


MOUTH_LABELS = {"mouth", "mouth_open", "mouth_roi", "lip", "lips"}


def clamp(value, low, high):
    return max(low, min(high, value))


def crop_bbox(frame, box_xyxy):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(float(v)) for v in box_xyxy]

    x1 = clamp(x1, 0, w - 1)
    y1 = clamp(y1, 0, h - 1)
    x2 = clamp(x2, 0, w)
    y2 = clamp(y2, 0, h)

    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0, 3), dtype=frame.dtype)

    return frame[y1:y2, x1:x2]


def mouth_roi_from_person_box(frame, box_xyxy):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    box_w = max(x2 - x1, 1.0)
    box_h = max(y2 - y1, 1.0)

    mouth_x1 = int(clamp(x1 + 0.20 * box_w, 0, w - 1))
    mouth_x2 = int(clamp(x2 - 0.20 * box_w, mouth_x1 + 1, w))
    mouth_y1 = int(clamp(y1 + 0.55 * box_h, 0, h - 1))
    mouth_y2 = int(clamp(y1 + 0.95 * box_h, mouth_y1 + 1, h))

    return frame[mouth_y1:mouth_y2, mouth_x1:mouth_x2]


def fallback_roi(frame):
    h, w = frame.shape[:2]
    crop_w = max(int(w * 0.42), 1)
    crop_h = max(int(h * 0.28), 1)
    x1 = max((w - crop_w) // 2, 0)
    y1 = max(int(h * 0.58), 0)
    x2 = min(x1 + crop_w, w)
    y2 = min(y1 + crop_h, h)
    return frame[y1:y2, x1:x2]


def detect_mouth_box(frame, model, imgsz=320, mouth_labels=MOUTH_LABELS):
    results = model.predict(frame, device="cpu", imgsz=imgsz, verbose=False)
    if not results:
        return None, None

    result = results[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return None, None

    names = getattr(result, "names", {})
    best_box = None
    best_conf = -1.0
    best_label = None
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
            best_label = label

    if best_box is not None:
        return best_box, best_label

    if best_person_box is not None:
        mouth_box = mouth_roi_from_person_box(frame, best_person_box)
        if mouth_box.size != 0:
            return best_person_box, "person"

    return None, None


def draw_box(frame, box_xyxy, label=None, conf=None):
    vis = frame.copy()
    x1, y1, x2, y2 = [int(float(v)) for v in box_xyxy]
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

    caption = label if label else "mouth"
    if conf is not None:
        caption = f"{caption} {conf:.2f}"

    cv2.putText(
        vis,
        caption,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return vis


def normalize_roi(roi):
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray_roi, (64, 64), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized, resized


def validate_video(video_path, weights_path, out_dir, target_fps=25, imgsz=320, max_frames=None):
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    boxes_dir = out_dir / "boxes"
    rois_dir = out_dir / "rois"
    tensors_dir = out_dir / "tensors"
    meta_dir = out_dir / "metadata"
    boxes_dir.mkdir(parents=True, exist_ok=True)
    rois_dir.mkdir(parents=True, exist_ok=True)
    tensors_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))

    print("YOLO class names:", model.names)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    stride = max(int(round(source_fps / target_fps)), 1)

    total = 0
    detected = 0
    fallback = 0
    saved = 0
    sampled_frames = []

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % stride != 0:
            frame_idx += 1
            continue

        total += 1
        box, label = detect_mouth_box(frame, model, imgsz=imgsz)

        if box is not None:
            detected += 1
            vis = draw_box(frame, box, label=label)
            if label == "person":
                roi = mouth_roi_from_person_box(frame, box)
            else:
                roi = crop_bbox(frame, box)
        else:
            fallback += 1
            vis = frame.copy()
            roi = fallback_roi(frame)

        if roi.size == 0:
            frame_idx += 1
            continue

        roi_normalized, roi_resized = normalize_roi(roi)
        sampled_frames.append(roi_normalized)

        cv2.imwrite(str(boxes_dir / f"frame_{saved:04d}.jpg"), vis)
        cv2.imwrite(str(rois_dir / f"frame_{saved:04d}.jpg"), roi_resized)
        np.save(tensors_dir / f"frame_{saved:04d}.npy", roi_normalized)
        with open(meta_dir / f"frame_{saved:04d}.json", "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "video_path": str(video_path),
                    "frame_index": frame_idx,
                    "saved_index": saved,
                    "target_fps": target_fps,
                    "imgsz": imgsz,
                    "label": label,
                    "roi_shape": list(roi.shape),
                    "tensor_shape": list(roi_normalized.shape),
                    "tensor_dtype": str(roi_normalized.dtype),
                },
                handle,
                indent=2,
            )
        saved += 1

        if max_frames is not None and saved >= max_frames:
            break

        frame_idx += 1

    cap.release()

    detection_rate = detected / total if total else 0.0
    fallback_rate = fallback / total if total else 0.0
    stacked_tensors = np.stack(sampled_frames, axis=0) if sampled_frames else None

    if stacked_tensors is not None:
        np.save(out_dir / "video_tensor.npy", stacked_tensors)

    print("\nValidation summary")
    print("------------------")
    print(f"Total sampled frames: {total}")
    print(f"Detected mouth frames: {detected}")
    print(f"Fallback frames: {fallback}")
    print(f"Detection rate: {detection_rate:.3f}")
    print(f"Fallback rate:   {fallback_rate:.3f}")
    if stacked_tensors is not None:
        print(f"Tensor shape:    {stacked_tensors.shape}")
    print(f"Saved to: {out_dir}")


if __name__ == "__main__":
    validate_video(
        video_path="C:/fyp/dataset/raw/s1/video/mpg_6000/bbaf2n.mpg",
        weights_path="C:/fyp/yolov8n.pt",
        out_dir="C:/fyp/yolo_validation_output",
        target_fps=25,
        imgsz=320,
        max_frames=50,
    )