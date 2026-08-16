"""
CPU-only training and evaluation loop for the GRID VSR pipeline.

This script trains a lightweight CNN-LSTM classifier on processed GRID tensors
and optionally mixes in augmented variants for robustness experiments.
"""

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from datetime import datetime
from torch import nn
from torch.utils.data import DataLoader, Dataset

from vsr_model import GrammarConfig, VSRNet


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT_DIR / "dataset" / "raw" / "grid_manifest.csv"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "dataset" / "processed"
DEFAULT_AUGMENTED_DIR = ROOT_DIR / "dataset" / "augmented"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "runs" / "vsr"

COMMANDS = ["bin", "lay", "place", "set"]
COLORS = ["blue", "green", "red", "white"]
PREPOSITIONS = ["at", "by", "in", "with"]
LETTERS = [chr(code) for code in range(ord("a"), ord("z") + 1) if chr(code) != "w"]
DIGITS = [str(digit) for digit in range(10)] + ["now"]
ADVERBS = ["again", "now", "please", "soon"]

GRAMMAR = GrammarConfig()
TOKEN_NORMALIZERS = {
	"command": lambda token: token.strip().lower(),
	"color": lambda token: token.strip().lower(),
	"preposition": lambda token: token.strip().lower(),
	"letter": lambda token: token.strip().lower(),
	"digit": lambda token: token.strip().lower(),
	"adverb": lambda token: token.strip().lower(),
}
DIGIT_ALIASES = {
	"zero": "0",
	"one": "1",
	"two": "2",
	"three": "3",
	"four": "4",
	"five": "5",
	"six": "6",
	"seven": "7",
	"eight": "8",
	"nine": "9",
	"0": "0",
	"1": "1",
	"2": "2",
	"3": "3",
	"4": "4",
	"5": "5",
	"6": "6",
	"7": "7",
	"8": "8",
	"9": "9",
	"now": "now",
}
TOKEN_TO_INDEX = {
	"command": {token: index for index, token in enumerate(COMMANDS)},
	"color": {token: index for index, token in enumerate(COLORS)},
	"preposition": {token: index for index, token in enumerate(PREPOSITIONS)},
	"letter": {token: index for index, token in enumerate(LETTERS)} | {token.upper(): index for index, token in enumerate(LETTERS)},
	"digit": {token: index for index, token in enumerate(DIGITS)},
	"adverb": {token: index for index, token in enumerate(ADVERBS)},
}


def normalize_token(token, category):
	normalized = TOKEN_NORMALIZERS[category](token)
	if category == "letter":
		return normalized
	if category == "digit":
		return DIGIT_ALIASES.get(normalized, normalized)
	return normalized


def read_manifest(manifest_path):
	with open(manifest_path, "r", newline="", encoding="utf-8") as handle:
		yield from csv.DictReader(handle)


def decode_tokens(tokens_json):
	return json.loads(tokens_json)


def token_to_class_index(tokens):
	command, color, preposition, letter, digit, adverb = [
		normalize_token(value, category)
		for value, category in zip(tokens, ["command", "color", "preposition", "letter", "digit", "adverb"])
	]
	if len(letter) == 1:
		letter = letter.upper()
	index = TOKEN_TO_INDEX["command"][command]
	index = index * GRAMMAR.color_size + TOKEN_TO_INDEX["color"][color]
	index = index * GRAMMAR.preposition_size + TOKEN_TO_INDEX["preposition"][preposition]
	index = index * GRAMMAR.letter_size + TOKEN_TO_INDEX["letter"][letter]
	index = index * GRAMMAR.digit_size + TOKEN_TO_INDEX["digit"][digit]
	index = index * GRAMMAR.adverb_size + TOKEN_TO_INDEX["adverb"][adverb]
	return index


def class_index_to_tokens(class_index):
	parts = []
	remaining = class_index
	for size, vocab in [
		(GRAMMAR.adverb_size, ADVERBS),
		(GRAMMAR.digit_size, DIGITS),
		(GRAMMAR.letter_size, LETTERS),
		(GRAMMAR.preposition_size, PREPOSITIONS),
		(GRAMMAR.color_size, COLORS),
		(GRAMMAR.command_size, COMMANDS),
	]:
		parts.append(vocab[remaining % size])
		remaining //= size
	return list(reversed(parts))


def normalize_tokens_for_display(tokens):
	command, color, preposition, letter, digit, adverb = tokens
	letter = letter.lower()
	digit = DIGIT_ALIASES.get(digit.lower(), digit.lower())
	return [command, color, preposition, letter, digit, adverb]


def load_tensor(path):
	array = np.load(path).astype(np.float32)
	if array.ndim == 4 and array.shape[1] == 1:
		array = array[:, 0, :, :]
	if array.ndim != 3:
		raise ValueError(f"expected 3D tensor at {path}, got {array.shape}")
	return torch.from_numpy(array[:, None, :, :])


def tensor_path_from_manifest_row(row, root_dir):
	split = row["split"]
	speaker_id = row["speaker_id"]
	video_name = Path(row["video_path"]).stem
	return Path(root_dir) / split / speaker_id / f"{speaker_id}_{video_name}.npy"


def augmented_tensor_paths(tensor_path, augmented_dir):
	relative = tensor_path.relative_to(DEFAULT_PROCESSED_DIR)
	base = Path(augmented_dir) / relative.parent / tensor_path.stem
	return [base.with_name(f"{tensor_path.stem}_blur.npy"), base.with_name(f"{tensor_path.stem}_dim.npy"), base.with_name(f"{tensor_path.stem}_noise.npy")]


class GridDataset(Dataset):
	def __init__(self, manifest_path, processed_dir, augmented_dir=None, include_augmented=False, split="train", limit=None, tensor_source="clean", augmented_variant="all"):
		self.samples = []
		self.processed_dir = Path(processed_dir)
		self.augmented_dir = Path(augmented_dir) if augmented_dir else None
		self.include_augmented = include_augmented and self.augmented_dir is not None
		self.tensor_source = tensor_source
		self.augmented_variant = augmented_variant

		for row in read_manifest(manifest_path):
			if row["split"] != split:
				continue
			base_path = tensor_path_from_manifest_row(row, self.processed_dir)
			if self.tensor_source == "clean" and base_path.exists():
				self.samples.append((base_path, token_to_class_index(decode_tokens(row["tokens_json"]))))
				if limit is not None and len(self.samples) >= limit:
					break
			elif self.tensor_source == "augmented" and self.augmented_dir is not None:
				for augmented_path in self.iter_augmented_paths(base_path):
					if augmented_path.exists():
						self.samples.append((augmented_path, token_to_class_index(decode_tokens(row["tokens_json"]))))
						if limit is not None and len(self.samples) >= limit:
							break
			if self.include_augmented:
				for augmented_path in augmented_tensor_paths(base_path, self.augmented_dir):
					if augmented_path.exists():
						self.samples.append((augmented_path, token_to_class_index(decode_tokens(row["tokens_json"]))))
						if limit is not None and len(self.samples) >= limit:
							break
			if limit is not None and len(self.samples) >= limit:
				break

	def iter_augmented_paths(self, base_path):
		if self.augmented_variant == "blur":
			return [self.augmented_tensor_path(base_path, "blur")]
		if self.augmented_variant == "dim":
			return [self.augmented_tensor_path(base_path, "dim")]
		if self.augmented_variant == "noise":
			return [self.augmented_tensor_path(base_path, "noise")]
		return [
			self.augmented_tensor_path(base_path, "blur"),
			self.augmented_tensor_path(base_path, "dim"),
			self.augmented_tensor_path(base_path, "noise"),
		]

	def augmented_tensor_path(self, base_path, suffix):
		relative = base_path.relative_to(self.processed_dir)
		return Path(self.augmented_dir) / relative.parent / f"{base_path.stem}_{suffix}.npy"

	def __len__(self):
		return len(self.samples)

	def __getitem__(self, index):
		path, label = self.samples[index]
		tensor = load_tensor(path)
		return tensor, torch.tensor(label, dtype=torch.long)


def collate_batch(batch):
	lengths = [item[0].shape[0] for item in batch]
	max_length = max(lengths)
	channels, height, width = batch[0][0].shape[1:]
	inputs = torch.zeros((len(batch), max_length, channels, height, width), dtype=torch.float32)
	for index, (tensor, _) in enumerate(batch):
		inputs[index, : tensor.shape[0]] = tensor
	labels = torch.stack([item[1] for item in batch])
	return inputs, labels, torch.tensor(lengths, dtype=torch.long)


@dataclass
class Metrics:
	loss: float
	sequence_accuracy: float
	wer: float
	cer: float
	sentence_accuracy: float
	inference_ms: float


def edit_distance(reference, hypothesis):
	rows = len(reference) + 1
	cols = len(hypothesis) + 1
	dp = np.zeros((rows, cols), dtype=np.int32)
	dp[:, 0] = np.arange(rows)
	dp[0, :] = np.arange(cols)
	for i in range(1, rows):
		for j in range(1, cols):
			cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
			dp[i, j] = min(
				dp[i - 1, j] + 1,
				dp[i, j - 1] + 1,
				dp[i - 1, j - 1] + cost,
			)
	return int(dp[-1, -1])


def sentence_to_char_sequence(tokens):
	return " ".join(tokens)


def evaluate_model(model, loader, device):
	criterion = nn.CrossEntropyLoss()
	model.eval()
	total_loss = 0.0
	total = 0
	correct = 0
	sentence_correct = 0
	wer_total = 0.0
	cer_total = 0.0
	inference_total = 0.0

	with torch.no_grad():
		for inputs, labels, _ in loader:
			inputs = inputs.to(device)
			labels = labels.to(device)

			start = time.perf_counter()
			logits = model(inputs)
			inference_total += (time.perf_counter() - start) * 1000.0

			loss = criterion(logits, labels)
			total_loss += float(loss.item()) * labels.size(0)
			predictions = torch.argmax(logits, dim=1)
			correct += int((predictions == labels).sum().item())
			total += labels.size(0)
			sentence_correct += int((predictions == labels).sum().item())

			for prediction, label in zip(predictions.tolist(), labels.tolist()):
				pred_tokens = normalize_tokens_for_display(class_index_to_tokens(prediction))
				true_tokens = normalize_tokens_for_display(class_index_to_tokens(label))
				wer_total += edit_distance(true_tokens, pred_tokens) / max(len(true_tokens), 1)
				true_chars = list(sentence_to_char_sequence(true_tokens))
				pred_chars = list(sentence_to_char_sequence(pred_tokens))
				cer_total += edit_distance(true_chars, pred_chars) / max(len(true_chars), 1)

	count = max(total, 1)
	return Metrics(
		loss=total_loss / count,
		sequence_accuracy=correct / count,
		wer=wer_total / count,
		cer=cer_total / count,
		sentence_accuracy=sentence_correct / count,
		inference_ms=inference_total / count,
	)


def train_model(args):
	device = torch.device("cpu")
	train_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, include_augmented=args.include_augmented, split="train", limit=args.sample_limit)
	val_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, include_augmented=False, split="val", limit=args.sample_limit)
	test_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, include_augmented=False, split="test", limit=args.sample_limit)

	train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
	val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
	test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

	model = VSRNet(grammar=GRAMMAR).to(device)
	optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
	criterion = nn.CrossEntropyLoss()
	best_val_loss = float("inf")
	patience_left = args.patience
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	output_dir = Path(args.output_dir) / timestamp
	output_dir.mkdir(parents=True, exist_ok=True)

	for epoch in range(1, args.epochs + 1):
		model.train()
		running_loss = 0.0
		seen = 0
		for inputs, labels, _ in train_loader:
			inputs = inputs.to(device)
			labels = labels.to(device)
			optimizer.zero_grad(set_to_none=True)
			logits = model(inputs)
			loss = criterion(logits, labels)
			loss.backward()
			optimizer.step()
			running_loss += float(loss.item()) * labels.size(0)
			seen += labels.size(0)

		train_loss = running_loss / max(seen, 1)
		val_metrics = evaluate_model(model, val_loader, device)
		print(f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_metrics.loss:.4f} val_acc={val_metrics.sequence_accuracy:.4f}")

		checkpoint = output_dir / "last.pt"
		torch.save({"model_state": model.state_dict(), "epoch": epoch}, checkpoint)

		if val_metrics.loss < best_val_loss:
			best_val_loss = val_metrics.loss
			patience_left = args.patience
			torch.save({"model_state": model.state_dict(), "epoch": epoch}, output_dir / "best.pt")
		else:
			patience_left -= 1
			if patience_left <= 0:
				print("early stopping triggered")
				break

	best_path = output_dir / "best.pt"
	if best_path.exists():
		state = torch.load(best_path, map_location=device)
		model.load_state_dict(state["model_state"])

	test_metrics = evaluate_model(model, test_loader, device)
	metrics_path = output_dir / "metrics.json"
	with open(metrics_path, "w", encoding="utf-8") as handle:
		json.dump(test_metrics.__dict__, handle, indent=2)

	print(
		f"test_loss={test_metrics.loss:.4f} sequence_accuracy={test_metrics.sequence_accuracy:.4f} "
		f"wer={test_metrics.wer:.4f} cer={test_metrics.cer:.4f} sentence_accuracy={test_metrics.sentence_accuracy:.4f} "
		f"inference_ms={test_metrics.inference_ms:.2f}"
	)
	print(f"metrics written to {metrics_path}")


def parse_args():
	parser = argparse.ArgumentParser(description="Train and evaluate a CPU-only GRID VSR model.")
	parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
	parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
	parser.add_argument("--augmented-dir", type=Path, default=DEFAULT_AUGMENTED_DIR)
	parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
	parser.add_argument("--batch-size", type=int, default=4)
	parser.add_argument("--epochs", type=int, default=10)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--patience", type=int, default=3)
	parser.add_argument("--sample-limit", type=int, default=None, help="Optional cap on samples per split for smoke tests")
	parser.add_argument("--include-augmented", action="store_true", help="Mix augmented training tensors into the train split")
	return parser.parse_args()


def main():
	args = parse_args()
	train_model(args)


if __name__ == "__main__":
	main()