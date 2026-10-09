import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.append(str(SCRIPTS_DIR))

from train_vsr import GridDataset, Metrics, indices_to_tokens, load_model_state, multi_head_loss, optimizer_parameter_groups, predictions_from_logits, tokens_to_indices, train_model  # noqa: E402
import vsr_experiments  # noqa: E402
from vsr_model import TOKEN_CATEGORIES, VSRNet  # noqa: E402


class VSRPipelineTests(unittest.TestCase):
	def test_multiclass_training_reduces_loss(self):
		torch.manual_seed(3)
		model = VSRNet(
			feature_dim=16,
			lstm_hidden=24,
			lstm_layers=1,
			checkpoint_encoder=False,
			frontend_dropout=0.0,
			temporal_dropout=0.0,
			classifier_dropout=0.0,
		).train()
		optimizer = torch.optim.AdamW(optimizer_parameter_groups(model, 0.0), lr=3e-3)
		criterion = torch.nn.CrossEntropyLoss()
		inputs = torch.stack([
			torch.zeros(5, 1, 16, 16),
			torch.ones(5, 1, 16, 16),
		])
		labels = torch.tensor([
			[0, 0, 0, 0, 0, 0],
			[1, 1, 1, 1, 1, 1],
		])
		lengths = torch.tensor([5, 5])
		losses = []
		for _ in range(8):
			optimizer.zero_grad(set_to_none=True)
			logits = model(inputs, lengths)
			loss = multi_head_loss(logits, labels, criterion)
			losses.append(float(loss.detach()))
			loss.backward()
			optimizer.step()

		self.assertLess(losses[-1], losses[0] * 0.7)
		self.assertGreater(sum(parameter.grad.norm().item() for parameter in model.encoder.parameters()), 0.0)
		self.assertEqual(predictions_from_logits(model(inputs, lengths)).shape, (2, 6))

	def test_spatial_encoder_is_independent_of_frame_chunk_size(self):
		torch.manual_seed(7)
		full = VSRNet(feature_dim=16, lstm_hidden=24, lstm_layers=1, encoder_chunk_size=12).train()
		chunked = VSRNet(feature_dim=16, lstm_hidden=24, lstm_layers=1, encoder_chunk_size=3).train()
		chunked.load_state_dict(full.state_dict())
		for model in (full, chunked):
			for module in model.encoder.modules():
				if isinstance(module, torch.nn.Dropout):
					module.eval()
		inputs = torch.randn(2, 6, 1, 32, 32)

		full_features = full._encode_frames(inputs.reshape(12, 1, 32, 32))
		chunked_features = chunked._encode_frames(inputs.reshape(12, 1, 32, 32))

		torch.testing.assert_close(full_features, chunked_features)

	def test_incompatible_checkpoint_state_is_rejected(self):
		model = VSRNet(feature_dim=16, lstm_hidden=24, lstm_layers=1)
		state = model.state_dict()
		state.pop("encoder.net.0.weight")

		with self.assertRaises(RuntimeError):
			load_model_state(model, state)

	def test_sentence_accuracy_uses_consistent_serialized_name(self):
		metrics = Metrics(0.5, 0.6, 0.55, 0.4, 0.3, 0.2, 1.0, {}, {})

		self.assertIn("sentence_accuracy", metrics.__dict__)
		self.assertNotIn("sequence_accuracy", metrics.__dict__)
		self.assertEqual(metrics.sequence_accuracy, metrics.sentence_accuracy)

	def test_model_returns_one_head_per_grammar_position(self):
		model = VSRNet(feature_dim=16, lstm_hidden=24, lstm_layers=1).eval()
		inputs = torch.randn(2, 6, 1, 32, 32)
		outputs = model(inputs, torch.tensor([6, 3]))

		self.assertEqual(tuple(outputs), TOKEN_CATEGORIES)
		self.assertEqual(outputs["command"].shape, (2, 4))
		self.assertEqual(outputs["letter"].shape, (2, 25))
		self.assertEqual(outputs["digit"].shape, (2, 10))

	def test_attention_uses_valid_frames_and_ordered_word_positions(self):
		model = VSRNet(feature_dim=16, lstm_hidden=24, lstm_layers=1).eval()
		inputs = torch.randn(2, 12, 1, 32, 32)
		_, attention = model(inputs, torch.tensor([12, 7]), return_attention=True)

		for category in TOKEN_CATEGORIES:
			torch.testing.assert_close(attention[category].sum(dim=1), torch.ones(2))
			self.assertEqual(float(attention[category][1, 7:].sum().detach()), 0.0)
		command_center = (attention["command"][0] * torch.arange(12)).sum()
		adverb_center = (attention["adverb"][0] * torch.arange(12)).sum()
		self.assertLess(float(command_center.detach()), float(adverb_center.detach()))

	def test_length_aware_output_ignores_padded_frames(self):
		torch.manual_seed(1)
		model = VSRNet(feature_dim=16, lstm_hidden=24, lstm_layers=1).eval()
		real_frames = torch.randn(1, 3, 1, 32, 32)
		padded = torch.cat([real_frames, torch.randn(1, 4, 1, 32, 32)], dim=1)

		short_output = model(real_frames, torch.tensor([3]))
		padded_output = model(padded, torch.tensor([3]))

		for category in TOKEN_CATEGORIES:
			torch.testing.assert_close(short_output[category], padded_output[category])

	def test_token_indices_round_trip(self):
		tokens = ["place", "red", "with", "q", "7", "soon"]
		self.assertEqual(indices_to_tokens(tokens_to_indices(tokens)), tokens)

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

	def test_training_entry_point_completes_one_epoch(self):
		with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary_dir:
			tmp_path = Path(temporary_dir)
			processed = tmp_path / "processed"
			manifest = tmp_path / "manifest.csv"
			rows = []
			for split, speaker in (("train", "s1"), ("val", "s2"), ("test", "s3")):
				tensor_dir = processed / split / speaker
				tensor_dir.mkdir(parents=True)
				np.save(tensor_dir / f"{speaker}_demo.npy", np.zeros((3, 1, 16, 16), dtype=np.float32))
				rows.append({
					"split": split,
					"speaker_id": speaker,
					"video_path": "demo.mpg",
					"tokens_json": json.dumps(["bin", "blue", "at", "a", "zero", "again"]),
				})

			with manifest.open("w", newline="", encoding="utf-8") as handle:
				writer = csv.DictWriter(handle, fieldnames=["split", "speaker_id", "video_path", "tokens_json"])
				writer.writeheader()
				writer.writerows(rows)

			args = SimpleNamespace(
				manifest=manifest,
				processed_dir=processed,
				augmented_dir=tmp_path / "augmented",
				output_dir=tmp_path / "runs",
				batch_size=1,
				epochs=1,
				lr=1e-3,
				weight_decay=1e-4,
				grad_clip=5.0,
				patience=1,
				seed=42,
				num_workers=0,
				sample_limit=1,
				include_augmented=False,
			)
			train_model(args)

			self.assertEqual(len(list((tmp_path / "runs").glob("*/best.pt"))), 1)
			self.assertEqual(len(list((tmp_path / "runs").glob("*/metrics.json"))), 1)
			metrics_path = next((tmp_path / "runs").glob("*/metrics.json"))
			metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
			self.assertIn("sentence_accuracy", metrics)

	def test_robustness_fit_resumes_at_next_epoch(self):
		class TinyVSRNet(torch.nn.Module):
			def __init__(self, grammar=None):
				super().__init__()
				self.weight = torch.nn.Parameter(torch.zeros(1))
				self.grammar = grammar

			def forward(self, inputs, lengths):
				batch_size = inputs.shape[0]
				return {
					category: self.weight.expand(batch_size, size)
					for category, size in self.grammar.category_sizes.items()
				}

		metrics = Metrics(
			loss=1.0,
			word_accuracy=0.2,
			balanced_token_accuracy=0.2,
			sentence_accuracy=0.0,
			wer=0.8,
			cer=0.5,
			inference_ms=1.0,
			per_token_accuracy={category: 0.2 for category in TOKEN_CATEGORIES},
			prediction_unique_counts={category: 2 for category in TOKEN_CATEGORIES},
		)
		batch = (
			torch.zeros(1, 2, 1, 4, 4),
			torch.zeros(1, len(TOKEN_CATEGORIES), dtype=torch.long),
			torch.tensor([2]),
		)
		args = SimpleNamespace(
			weight_decay=0.0,
			lr=1e-3,
			label_smoothing=0.0,
			patience=3,
			grad_clip=5.0,
			min_delta=1e-4,
			epochs=1,
		)

		with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary_dir:
			output_dir = Path(temporary_dir) / "robustness"
			with patch.object(vsr_experiments, "VSRNet", TinyVSRNet), patch.object(vsr_experiments, "evaluate_model", return_value=metrics):
				vsr_experiments.fit_model([batch], [batch], output_dir, args)
				args.epochs = 2
				vsr_experiments.fit_model([batch], [batch], output_dir, args, resume_path=output_dir / "last.pt")

			checkpoint = torch.load(output_dir / "last.pt", map_location="cpu")
			history = json.loads((output_dir / "history.json").read_text(encoding="utf-8"))
			self.assertEqual(checkpoint["epoch"], 2)
			self.assertEqual([row["epoch"] for row in history], [1, 2])
			self.assertIn("training_state", checkpoint)

	def test_joint_accuracy_score_includes_sentence_accuracy(self):
		metrics = SimpleNamespace(
			word_accuracy=0.6,
			balanced_token_accuracy=0.5,
			sentence_accuracy=0.1,
		)
		self.assertAlmostEqual(vsr_experiments.joint_accuracy_score(metrics), 0.4)

	def test_clean_augmented_sampler_balances_aggregate_weight(self):
		with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary_dir:
			root = Path(temporary_dir)
			clean_root = root / "clean"
			augmented_root = root / "augmented"
			dataset = SimpleNamespace(
				processed_dir=clean_root,
				samples=[
					(clean_root / "a.npy", 0),
					(clean_root / "b.npy", 0),
					*((augmented_root / f"{index}.npy", 0) for index in range(6)),
				],
			)
			sampler = vsr_experiments.clean_augmented_sampler(
				dataset,
				clean_fraction=0.5,
				generator=torch.Generator().manual_seed(42),
			)
			weights = sampler.weights.tolist()
			self.assertAlmostEqual(sum(weights[:2]), 0.5)
			self.assertAlmostEqual(sum(weights[2:]), 0.5)


if __name__ == "__main__":
	unittest.main()
