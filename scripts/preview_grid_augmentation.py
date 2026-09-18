"""Generate a PNG comparison of the synthetic GRID augmentations."""

import argparse
import zlib
from pathlib import Path

import cv2
import numpy as np

from grid_augmentation import (
	DEFAULT_INPUT_DIR,
	augment_blur,
	augment_dim,
	augment_noise,
	ensure_frame_array,
	iter_tensor_files,
	to_uint8,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = ROOT_DIR / "dataset" / "augmentation_preview.png"
ROW_LABEL_WIDTH = 100


def select_frame_indices(frame_count, columns):
	if frame_count < 1:
		raise ValueError("the input tensor contains no frames")
	if columns < 1:
		raise ValueError("columns must be at least 1")
	return np.linspace(0, frame_count - 1, min(columns, frame_count)).round().astype(int)


def make_preview(frames, columns=8, seed=1337):
	"""Return a labeled montage containing original, blur, dim, and noise rows."""
	frames = ensure_frame_array(frames)
	if frames.ndim != 3:
		raise ValueError(f"expected a 3D tensor shaped (frames, height, width), got {frames.shape}")

	indices = select_frame_indices(len(frames), columns)
	variants = (
		("Original", frames),
		("Blur", augment_blur(frames)),
		("Dim", augment_dim(frames)),
		("Noise", augment_noise(frames, seed=seed)),
	)
	frame_height, frame_width = frames.shape[1:]
	rows = []
	for label, variant in variants:
		label_tile = np.zeros((frame_height, ROW_LABEL_WIDTH), dtype=np.uint8)
		cv2.putText(
			label_tile,
			label,
			(6, max(16, frame_height // 2 + 6)),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.45,
			255,
			1,
			cv2.LINE_AA,
		)
		frame_tiles = [to_uint8(variant[index]) for index in indices]
		rows.append(np.concatenate([label_tile, *frame_tiles], axis=1))

	return np.concatenate(rows, axis=0)


def save_augmentation_preview(input_path, output_path=DEFAULT_OUTPUT_PATH, columns=8, seed=None):
	input_path = Path(input_path)
	output_path = Path(output_path)
	frames = np.load(input_path, allow_pickle=False)
	if seed is None:
		seed = zlib.crc32(str(input_path).encode("utf-8"))
	montage = make_preview(frames, columns=columns, seed=seed)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	if not cv2.imwrite(str(output_path), montage):
		raise RuntimeError(f"could not write preview: {output_path}")
	return output_path


def find_default_input(input_dir):
	try:
		return next(iter_tensor_files(input_dir))
	except StopIteration as exc:
		raise FileNotFoundError(f"no .npy tensors found in {input_dir}") from exc


def parse_args():
	parser = argparse.ArgumentParser(
		description="Create a PNG montage comparing the original GRID mouth frames with synthetic augmentations."
	)
	parser.add_argument(
		"input",
		type=Path,
		nargs="?",
		help="Input .npy tensor; defaults to the first tensor under --input-dir",
	)
	parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
	parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
	parser.add_argument("--columns", type=int, default=8, help="Number of evenly spaced frames to show")
	parser.add_argument("--seed", type=int, default=None, help="Optional deterministic Gaussian-noise seed")
	return parser.parse_args()


def main():
	args = parse_args()
	input_path = args.input if args.input is not None else find_default_input(args.input_dir)
	output_path = save_augmentation_preview(input_path, args.output, args.columns, args.seed)
	print(f"wrote augmentation preview: {output_path}")


if __name__ == "__main__":
	main()
