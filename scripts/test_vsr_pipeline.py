import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from train_vsr import GridDataset, class_index_to_tokens, token_to_class_index  # noqa: E402
from vsr_model import TOKEN_CATEGORIES, VSRNet  # noqa: E402


class VSRPipelineTests(unittest.TestCase):
	def test_model_returns_one_head_per_grammar_position(self):
		model = VSRNet(feature_dim=16, lstm_hidden=24, lstm_layers=1).eval()
		inputs = torch.randn(2, 6, 1, 32, 32)
		outputs = model(inputs, torch.tensor([6, 3]))

		self.assertEqual(tuple(outputs), TOKEN_CATEGORIES)
		self.assertEqual(outputs["command"].shape, (2, 4))
		self.assertEqual(outputs["letter"].shape, (2, 25))
		self.assertEqual(outputs["digit"].shape, (2, 11))

	def test_length_aware_output_ignores_padded_frames(self):
		torch.manual_seed(1)
		model = VSRNet(feature_dim=16, lstm_hidden=24, lstm_layers=1).eval()
		real_frames = torch.randn(1, 3, 1, 32, 32)
		padded = torch.cat([real_frames, torch.randn(1, 4, 1, 32, 32)], dim=1)

		short_output = model(real_frames, torch.tensor([3]))
		padded_output = model(padded, torch.tensor([3]))

		for category in TOKEN_CATEGORIES:
			torch.testing.assert_close(short_output[category], padded_output[category])

	def test_legacy_sentence_index_round_trip(self):
		tokens = ["place", "red", "with", "q", "7", "soon"]
		self.assertEqual(class_index_to_tokens(token_to_class_index(tokens)), tokens)

	def test_sample_limit_counts_utterances_and_keeps_augmentations(self):
		with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary_dir:
			tmp_path = Path(temporary_dir)
			processed = tmp_path / "processed"
			augmented = tmp_path / "augmented"
			clean_dir = processed / "train" / "s1"
			augmented_dir = augmented / "train" / "s1"
			clean_dir.mkdir(parents=True)
			augmented_dir.mkdir(parents=True)

			clean_path = clean_dir / "s1_demo.npy"
			array = np.zeros((3, 1, 8, 8), dtype=np.float32)
			np.save(clean_path, array)
			for suffix in ("blur", "dim", "noise"):
				np.save(augmented_dir / f"s1_demo_{suffix}.npy", array)

			manifest = tmp_path / "manifest.csv"
			with manifest.open("w", newline="", encoding="utf-8") as handle:
				writer = csv.DictWriter(handle, fieldnames=["split", "speaker_id", "video_path", "tokens_json"])
				writer.writeheader()
				writer.writerow({
					"split": "train",
					"speaker_id": "s1",
					"video_path": "demo.mpg",
					"tokens_json": json.dumps(["bin", "blue", "at", "a", "zero", "again"]),
				})

			dataset = GridDataset(
				manifest,
				processed,
				augmented,
				include_augmented=True,
				split="train",
				limit=1,
			)

			self.assertEqual(len(dataset), 4)
			_, label = dataset[0]
			self.assertEqual(label.shape, (6,))


if __name__ == "__main__":
	unittest.main()
