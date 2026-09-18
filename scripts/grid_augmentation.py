"""
CPU-only augmentation module for processed GRID mouth tensors.

Reads per-video .npy tensors from the processed dataset, applies three
deterministic synthetic perturbations, and writes a parallel augmented
dataset with blur, dimming, and Gaussian-noise variants.
"""

import argparse
import json
import zlib
from pathlib import Path

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = ROOT_DIR / "dataset" / "processed_mediapipe_p25_trimmed"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "dataset" / "augmented_mediapipe_p25_trimmed"
AUGMENTATION_VERSION = 2


def iter_tensor_files(input_dir):
	for path in sorted(Path(input_dir).rglob("*.npy")):
		yield path


def ensure_frame_array(tensor):
	array = np.asarray(tensor)
	if array.ndim == 4 and array.shape[1] == 1:
		array = array[:, 0, :, :]
	return array


def to_uint8(frame):
	return np.clip(frame * 255.0, 0, 255).astype(np.uint8)


def to_float(frame):
	return frame.astype(np.float32) / 255.0


def augment_blur(frames):
	output = []
	for frame in frames:
		uint8_frame = to_uint8(frame)
		blurred = cv2.GaussianBlur(uint8_frame, (5, 5), 0)
		output.append(to_float(blurred))
	return np.stack(output, axis=0)


def augment_dim(frames):
	return np.clip(frames.astype(np.float32) * 0.55 - (35.0 / 255.0), 0.0, 1.0)


def augment_noise(frames, seed=1337):
	rng = np.random.default_rng(seed)
	output = []
	for frame in frames:
		noise = rng.normal(loc=0.0, scale=0.08, size=frame.shape).astype(np.float32)
		noisy = np.clip(frame + noise, 0.0, 1.0)
		output.append(noisy.astype(np.float32))
	return np.stack(output, axis=0)


def output_paths(input_dir, output_dir, input_path):
	relative = input_path.relative_to(input_dir)
	base_dir = Path(output_dir) / relative.parent
	base_dir.mkdir(parents=True, exist_ok=True)
	return {
		"blur": base_dir / f"{input_path.stem}_blur.npy",
		"dim": base_dir / f"{input_path.stem}_dim.npy",
		"noise": base_dir / f"{input_path.stem}_noise.npy",
		"meta": base_dir / f"{input_path.stem}.json",
	}


def augment_directory(input_dir=DEFAULT_INPUT_DIR, output_dir=DEFAULT_OUTPUT_DIR, limit=None):
	processed = 0
	for tensor_path in iter_tensor_files(input_dir):
		if limit is not None and processed >= limit:
			break

		frames = np.load(tensor_path)
		frames = ensure_frame_array(frames)
		if frames.ndim != 3:
			print(f"skipped {tensor_path}: expected 3D tensor, got {frames.shape}")
			continue

		variants = {
			"blur": augment_blur(frames),
			"dim": augment_dim(frames),
			"noise": augment_noise(frames, seed=zlib.crc32(str(tensor_path).encode("utf-8"))),
		}
		paths = output_paths(Path(input_dir), output_dir, tensor_path)

		for name, array in variants.items():
			np.save(paths[name], array.astype(np.float32))

		with open(paths["meta"], "w", encoding="utf-8") as handle:
			json.dump(
				{
					"augmentation_version": AUGMENTATION_VERSION,
					"source_tensor": str(tensor_path),
					"output_variants": {key: str(path) for key, path in paths.items() if key != "meta"},
					"shape": list(frames.shape),
					"dtype": str(frames.dtype),
					"augmentations": ["blur", "dim", "noise"],
				},
				handle,
				indent=2,
			)

		processed += 1
		print(f"augmented {tensor_path} -> {paths['blur'].parent}")

	print(f"Augmented {processed} tensors.")
	manifest_path = Path(output_dir) / "_augmentation_manifest.json"
	manifest_path.parent.mkdir(parents=True, exist_ok=True)
	with open(manifest_path, "w", encoding="utf-8") as handle:
		json.dump(
			{
				"augmentation_version": AUGMENTATION_VERSION,
				"input_dir": str(input_dir),
				"processed_tensors": processed,
				"complete": limit is None,
			},
			handle,
			indent=2,
		)
	return processed


def parse_args():
	parser = argparse.ArgumentParser(description="Create synthetic GRID augmentations from processed tensors.")
	parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Directory containing processed .npy tensors")
	parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for augmented tensors")
	parser.add_argument("--limit", type=int, default=None, help="Optional limit for quick smoke tests")
	return parser.parse_args()


def main():
	args = parse_args()
	augment_directory(input_dir=args.input_dir, output_dir=args.output_dir, limit=args.limit)


if __name__ == "__main__":
	main()
