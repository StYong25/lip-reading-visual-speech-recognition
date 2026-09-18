"""Trim GRID leading/trailing silence from existing MediaPipe tensors.

This is a fast post-processing step: it uses each GRID ``.align`` file to map
the first and last spoken-word timestamps onto an existing mouth tensor. It
does not rerun MediaPipe or decode the source video.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = ROOT_DIR / "dataset" / "processed_mediapipe_p25"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "dataset" / "processed_mediapipe_p25_trimmed"
SILENCE_TOKENS = {"sil", "sp", "spn"}


@dataclass(frozen=True)
class AlignmentBounds:
    speech_start: int
    speech_end: int
    total_end: int
    words: tuple[str, ...]


def read_alignment_bounds(align_path):
    entries = []
    with open(align_path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 3:
                raise ValueError(f"invalid alignment line {line_number} in {align_path}: {line.strip()}")
            start, end, token = parts
            entries.append((int(start), int(end), token.lower()))

    if not entries:
        raise ValueError(f"empty alignment file: {align_path}")
    spoken = [entry for entry in entries if entry[2] not in SILENCE_TOKENS]
    if not spoken:
        raise ValueError(f"alignment contains no spoken words: {align_path}")

    total_end = max(end for _, end, _ in entries)
    if total_end <= 0:
        raise ValueError(f"alignment has invalid duration: {align_path}")
    return AlignmentBounds(
        speech_start=min(start for start, _, _ in spoken),
        speech_end=max(end for _, end, _ in spoken),
        total_end=total_end,
        words=tuple(token for _, _, token in spoken),
    )


def alignment_to_frame_bounds(bounds, frame_count, context_frames=3):
    if frame_count < 1:
        raise ValueError("tensor must contain at least one frame")
    if context_frames < 0:
        raise ValueError("context frames cannot be negative")

    start_ratio = bounds.speech_start / bounds.total_end
    end_ratio = bounds.speech_end / bounds.total_end
    start_frame = max(int(math.floor(start_ratio * frame_count)) - context_frames, 0)
    end_frame = min(int(math.ceil(end_ratio * frame_count)) + context_frames, frame_count)
    if end_frame <= start_frame:
        raise ValueError(
            f"invalid mapped speech range [{start_frame}, {end_frame}) for {frame_count} frames"
        )
    return start_frame, end_frame


def resample_sequence_linear(sequence, target_length):
    sequence = np.asarray(sequence, dtype=np.float32)
    if target_length is None or len(sequence) == target_length:
        return sequence
    if target_length < 1:
        raise ValueError("target length must be at least 1")
    if len(sequence) == 1:
        return np.repeat(sequence, target_length, axis=0)

    positions = np.linspace(0, len(sequence) - 1, target_length, dtype=np.float32)
    left = np.floor(positions).astype(np.int64)
    right = np.minimum(left + 1, len(sequence) - 1)
    weight = (positions - left).reshape((-1,) + (1,) * (sequence.ndim - 1))
    return ((1.0 - weight) * sequence[left] + weight * sequence[right]).astype(np.float32)


def trim_tensor(tensor, bounds, context_frames=3, target_length=None, min_speech_frames=20):
    tensor = np.asarray(tensor, dtype=np.float32)
    if tensor.ndim != 4 or tensor.shape[1] != 1:
        raise ValueError(f"expected tensor shaped [time, 1, height, width], got {tensor.shape}")

    start_frame, end_frame = alignment_to_frame_bounds(
        bounds,
        len(tensor),
        context_frames=context_frames,
    )
    trimmed = tensor[start_frame:end_frame]
    if len(trimmed) < min_speech_frames:
        raise ValueError(
            f"mapped speech region has only {len(trimmed)} frames; minimum is {min_speech_frames}"
        )
    return resample_sequence_linear(trimmed, target_length), start_frame, end_frame


def process_tensor(tensor_path, input_dir, output_dir, context_frames, target_length, min_speech_frames):
    tensor_path = Path(tensor_path)
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    relative_path = tensor_path.relative_to(input_dir)
    source_meta_path = tensor_path.with_suffix(".json")
    if not source_meta_path.exists():
        raise FileNotFoundError(f"metadata file not found: {source_meta_path}")

    with open(source_meta_path, "r", encoding="utf-8") as handle:
        source_metadata = json.load(handle)
    align_path = Path(source_metadata["align_path"])
    bounds = read_alignment_bounds(align_path)
    source_tensor = np.load(tensor_path)
    trimmed, start_frame, end_frame = trim_tensor(
        source_tensor,
        bounds,
        context_frames=context_frames,
        target_length=target_length,
        min_speech_frames=min_speech_frames,
    )

    output_tensor_path = output_dir / relative_path
    output_meta_path = output_tensor_path.with_suffix(".json")
    output_tensor_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_tensor_path, trimmed)

    output_metadata = {
        **source_metadata,
        "shape": list(trimmed.shape),
        "dtype": str(trimmed.dtype),
        "silence_trimming": {
            "source_tensor": str(tensor_path),
            "original_shape": list(source_tensor.shape),
            "alignment": asdict(bounds),
            "context_frames": context_frames,
            "source_frame_start": start_frame,
            "source_frame_end_exclusive": end_frame,
            "frames_before_resampling": end_frame - start_frame,
            "target_length": int(trimmed.shape[0]),
            "resampling": "linear" if target_length is not None else "none",
        },
    }
    with open(output_meta_path, "w", encoding="utf-8") as handle:
        json.dump(output_metadata, handle, indent=2)
    return output_tensor_path, output_metadata["silence_trimming"]


def process_directory(
    input_dir=DEFAULT_INPUT_DIR,
    output_dir=DEFAULT_OUTPUT_DIR,
    context_frames=3,
    target_length=None,
    min_speech_frames=20,
    limit=None,
    overwrite=False,
):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    processed = 0
    skipped = 0
    reused = 0

    for tensor_path in sorted(input_dir.rglob("*.npy")):
        if limit is not None and processed >= limit:
            break
        output_tensor_path = output_dir / tensor_path.relative_to(input_dir)
        output_meta_path = output_tensor_path.with_suffix(".json")
        if output_tensor_path.exists() and output_meta_path.exists() and not overwrite:
            processed += 1
            reused += 1
            continue

        try:
            output_tensor_path, diagnostics = process_tensor(
                tensor_path,
                input_dir,
                output_dir,
                context_frames,
                target_length,
                min_speech_frames,
            )
        except Exception as exc:
            skipped += 1
            print(f"skipped {tensor_path}: {exc}")
            continue

        processed += 1
        print(
            f"wrote {output_tensor_path} "
            f"source_frames=[{diagnostics['source_frame_start']}, "
            f"{diagnostics['source_frame_end_exclusive']}) "
            f"speech_frames={diagnostics['frames_before_resampling']} "
            f"output_frames={diagnostics['target_length']}"
        )

    print(f"Processed {processed} tensors, skipped {skipped}, reused {reused}.")
    return processed, skipped


def parse_args():
    parser = argparse.ArgumentParser(description="Trim GRID silence from existing MediaPipe mouth tensors.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--context-frames", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=0, help="Output frames; 0 preserves the trimmed native length")
    parser.add_argument("--min-speech-frames", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    process_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        context_frames=args.context_frames,
        target_length=args.sequence_length or None,
        min_speech_frames=args.min_speech_frames,
        limit=args.limit,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
