import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.append(str(SCRIPTS_DIR))

from grid_augmentation import augment_dim, augment_noise  # noqa: E402
from preview_grid_augmentation import make_preview, save_augmentation_preview  # noqa: E402


class GridAugmentationTests(unittest.TestCase):
	def test_dim_clips_negative_values_instead_of_reflecting_them(self):
		frames = np.array([[[0.0, 0.2, 1.0]]], dtype=np.float32)
		dimmed = augment_dim(frames)

		self.assertEqual(float(dimmed[0, 0, 0]), 0.0)
		self.assertEqual(float(dimmed[0, 0, 1]), 0.0)
		self.assertAlmostEqual(float(dimmed[0, 0, 2]), 0.55 - 35.0 / 255.0, places=6)

	def test_noise_seed_changes_the_generated_pattern(self):
		frames = np.full((2, 4, 4), 0.5, dtype=np.float32)

		first = augment_noise(frames, seed=1)
		second = augment_noise(frames, seed=2)

		self.assertFalse(np.array_equal(first, second))

	def test_preview_has_four_labeled_rows_and_selected_columns(self):
		frames = np.full((5, 12, 16), 0.5, dtype=np.float32)

		preview = make_preview(frames, columns=3, seed=1)

		self.assertEqual(preview.shape, (4 * 12, 100 + 3 * 16))
		self.assertEqual(preview.dtype, np.uint8)

	def test_preview_is_written_as_png(self):
		import tempfile

		with tempfile.TemporaryDirectory() as temp_dir:
			tensor_path = Path(temp_dir) / "sample.npy"
			preview_path = Path(temp_dir) / "preview.png"
			np.save(tensor_path, np.full((3, 8, 8), 0.5, dtype=np.float32))

			result = save_augmentation_preview(tensor_path, preview_path, columns=2, seed=1)

			self.assertEqual(result, preview_path)
			self.assertIsNotNone(__import__("cv2").imread(str(preview_path)))


if __name__ == "__main__":
	unittest.main()
