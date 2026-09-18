"""
CPU-only training and evaluation loop for the GRID VSR pipeline.

This script trains a lightweight CNN-LSTM classifier on processed GRID tensors
and optionally mixes in augmented variants for robustness experiments.
"""

import argparse
import csv
import json
import time
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from datetime import datetime
from torch import nn
from torch.utils.data import DataLoader, Dataset

from vsr_model import TOKEN_CATEGORIES, GrammarConfig, VSRNet


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT_DIR / "dataset" / "raw" / "grid_manifest.csv"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "dataset" / "processed_mediapipe_p25_trimmed"
DEFAULT_AUGMENTED_DIR = ROOT_DIR / "dataset" / "augmented_mediapipe_p25_trimmed"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "runs" / "vsr"

COMMANDS = ["bin", "lay", "place", "set"]
COLORS = ["blue", "green", "red", "white"]
PREPOSITIONS = ["at", "by", "in", "with"]
LETTERS = [chr(code) for code in range(ord("a"), ord("z") + 1) if chr(code) != "w"]
DIGITS = [str(digit) for digit in range(10)]
ADVERBS = ["again", "now", "please", "soon"]

GRAMMAR = GrammarConfig()
HEAD_LOSS_WEIGHTS = {
	"command": 0.50,
	"color": 0.75,
	"preposition": 1.00,
	"letter": 2.00,
	"digit": 1.50,
	"adverb": 1.25,
}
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


def tokens_to_indices(tokens):
	command, color, preposition, letter, digit, adverb = [
		normalize_token(value, category)
		for value, category in zip(tokens, TOKEN_CATEGORIES)
	]
	if len(letter) == 1:
		letter = letter.upper()
	return [
		TOKEN_TO_INDEX["command"][command],
		TOKEN_TO_INDEX["color"][color],
		TOKEN_TO_INDEX["preposition"][preposition],
		TOKEN_TO_INDEX["letter"][letter],
		TOKEN_TO_INDEX["digit"][digit],
		TOKEN_TO_INDEX["adverb"][adverb],
	]


def indices_to_tokens(indices):
	vocabularies = [COMMANDS, COLORS, PREPOSITIONS, LETTERS, DIGITS, ADVERBS]
	return [vocabulary[int(index)] for vocabulary, index in zip(vocabularies, indices)]


def normalize_tokens_for_display(tokens):
	command, color, preposition, letter, digit, adverb = tokens
	letter = letter.lower()
	digit = DIGIT_ALIASES.get(digit.lower(), digit.lower())
	return [command, color, preposition, letter, digit, adverb]


def load_tensor(path):
	# Avoid the unconditional astype copy: preprocessed files are normally
	# already float32, so one 1.17 MiB sequence allocation is sufficient.
	array = np.load(path)
	if array.dtype != np.float32:
		array = array.astype(np.float32)
	if array.ndim == 4 and array.shape[1] == 1:
		array = array[:, 0, :, :]
	if array.ndim != 3:
		raise ValueError(f"expected 3D tensor at {path}, got {array.shape}")
	return torch.from_numpy(array[:, None, :, :])


def augment_tensor(tensor):
	"""Apply lightweight online augmentation without changing tensor shape."""
	tensor = tensor.clone()
	if torch.rand(()) < 0.8:
		mean = tensor.mean()
		contrast = 0.85 + 0.30 * torch.rand(())
		brightness = -0.05 + 0.10 * torch.rand(())
		tensor = (tensor - mean) * contrast + mean + brightness
	if torch.rand(()) < 0.35:
		tensor = tensor + torch.randn_like(tensor) * 0.015
	if torch.rand(()) < 0.5:
		tensor = torch.flip(tensor, dims=[-1])
	if torch.rand(()) < 0.5:
		shift_x = int(torch.randint(-3, 4, ()).item())
		shift_y = int(torch.randint(-3, 4, ()).item())
		tensor = torch.roll(tensor, shifts=(shift_y, shift_x), dims=(-2, -1))
		if shift_y > 0:
			tensor[..., :shift_y, :] = 0
		elif shift_y < 0:
			tensor[..., shift_y:, :] = 0
		if shift_x > 0:
			tensor[..., :, :shift_x] = 0
		elif shift_x < 0:
			tensor[..., :, shift_x:] = 0
	if len(tensor) > 5 and torch.rand(()) < 0.3:
		mask_count = max(int(round(len(tensor) * 0.05)), 1)
		indices = torch.randperm(len(tensor))[:mask_count]
		tensor[indices] = tensor.mean(dim=0, keepdim=True)
	return tensor.clamp_(0.0, 1.0)


def tensor_path_from_manifest_row(row, root_dir):
	split = row["split"]
	speaker_id = row["speaker_id"]
	video_name = Path(row["video_path"]).stem
	return Path(root_dir) / split / speaker_id / f"{speaker_id}_{video_name}.npy"


def augmented_tensor_paths(tensor_path, processed_dir, augmented_dir):
	relative = tensor_path.relative_to(processed_dir)
	base = Path(augmented_dir) / relative.parent / tensor_path.stem
	return [base.with_name(f"{tensor_path.stem}_blur.npy"), base.with_name(f"{tensor_path.stem}_dim.npy"), base.with_name(f"{tensor_path.stem}_noise.npy")]


class GridDataset(Dataset):
	def __init__(self, manifest_path, processed_dir, augmented_dir=None, include_augmented=False, split="train", limit=None, tensor_source="clean", augmented_variant="all", online_augmentation=False, sample_seed=42):
		self.samples = []
		self.expected_utterances = 0
		self.missing_clean_tensors = []
		self.processed_dir = Path(processed_dir)
		self.augmented_dir = Path(augmented_dir) if augmented_dir else None
		self.include_augmented = include_augmented and self.augmented_dir is not None
		self.tensor_source = tensor_source
		self.augmented_variant = augmented_variant
		self.online_augmentation = online_augmentation

		rows = [row for row in read_manifest(manifest_path) if row["split"] == split]
		if limit is not None:
			random.Random(sample_seed).shuffle(rows)
		selected_utterances = 0
		for row in rows:
			self.expected_utterances += 1
			base_path = tensor_path_from_manifest_row(row, self.processed_dir)
			label = tokens_to_indices(decode_tokens(row["tokens_json"]))
			utterance_samples = []
			if self.tensor_source == "clean" and base_path.exists():
				utterance_samples.append((base_path, label))
			elif self.tensor_source == "clean":
				self.missing_clean_tensors.append(base_path)
			elif self.tensor_source == "augmented" and self.augmented_dir is not None:
				for augmented_path in self.iter_augmented_paths(base_path):
					if augmented_path.exists():
						utterance_samples.append((augmented_path, label))
			if self.include_augmented:
				for augmented_path in augmented_tensor_paths(base_path, self.processed_dir, self.augmented_dir):
					if augmented_path.exists():
						utterance_samples.append((augmented_path, label))
			if not utterance_samples:
				continue
			self.samples.extend(utterance_samples)
			selected_utterances += 1
			if limit is not None and selected_utterances >= limit:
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
		if self.online_augmentation:
			tensor = augment_tensor(tensor)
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
	word_accuracy: float
	balanced_token_accuracy: float
	sentence_accuracy: float
	wer: float
	cer: float
	inference_ms: float
	per_token_accuracy: dict
	prediction_unique_counts: dict

	@property
	def sequence_accuracy(self):
		"""Backward-compatible alias for callers using the old metric name."""
		return self.sentence_accuracy


def multi_head_loss(logits, labels, criterion, head_weights=HEAD_LOSS_WEIGHTS):
	weighted_losses = [
		head_weights[category] * criterion(logits[category], labels[:, index])
		for index, category in enumerate(TOKEN_CATEGORIES)
	]
	return torch.stack(weighted_losses).sum() / sum(head_weights.values())


def predictions_from_logits(logits):
	return torch.stack([
		torch.argmax(logits[category], dim=1)
		for category in TOKEN_CATEGORIES
	], dim=1)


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


def seed_everything(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)


def optimizer_parameter_groups(model, weight_decay):
	"""Avoid decaying biases and normalization scales."""
	decay = []
	no_decay = []
	for name, parameter in model.named_parameters():
		if not parameter.requires_grad:
			continue
		if parameter.ndim == 1 or name.endswith(".bias"):
			no_decay.append(parameter)
		else:
			decay.append(parameter)
	return [
		{"params": decay, "weight_decay": weight_decay},
		{"params": no_decay, "weight_decay": 0.0},
	]


def gradient_norm(module):
	return float(sum(
		parameter.grad.detach().norm().item()
		for parameter in module.parameters()
		if parameter.grad is not None
	))


def load_model_state(model, state_dict):
	"""Load only checkpoints that exactly match the current architecture."""
	model.load_state_dict(state_dict, strict=True)


def checkpoint_payload(model, optimizer, scheduler, epoch, args, validation_metrics=None):
	payload = {
		"model_state": model.state_dict(),
		"optimizer_state": optimizer.state_dict(),
		"scheduler_state": scheduler.state_dict(),
		"epoch": epoch,
		"grammar": asdict(GRAMMAR),
		"vocabularies": {
			"command": COMMANDS,
			"color": COLORS,
			"preposition": PREPOSITIONS,
			"letter": LETTERS,
			"digit": DIGITS,
			"adverb": ADVERBS,
		},
		"arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
		"head_loss_weights": HEAD_LOSS_WEIGHTS,
		"architecture": "spatial_batchnorm_fullbatch_temporal_conv_bigru_position_attention",
	}
	if validation_metrics is not None:
		payload["validation_metrics"] = validation_metrics.__dict__
	return payload


def evaluate_model(model, loader, device, label_smoothing=0.0):
	criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
	model.eval()
	total_loss = 0.0
	total = 0
	word_correct = 0
	sentence_correct = 0
	category_correct = {category: 0 for category in TOKEN_CATEGORIES}
	predicted_classes = {category: set() for category in TOKEN_CATEGORIES}
	word_edit_total = 0
	word_reference_total = 0
	char_edit_total = 0
	char_reference_total = 0
	inference_total = 0.0

	with torch.no_grad():
		for inputs, labels, lengths in loader:
			inputs = inputs.to(device)
			labels = labels.to(device)

			start = time.perf_counter()
			logits = model(inputs, lengths)
			inference_total += (time.perf_counter() - start) * 1000.0

			loss = multi_head_loss(logits, labels, criterion)
			total_loss += float(loss.item()) * labels.size(0)
			predictions = predictions_from_logits(logits)
			matches = predictions == labels
			word_correct += int(matches.sum().item())
			total += labels.size(0)
			sentence_correct += int(matches.all(dim=1).sum().item())
			for index, category in enumerate(TOKEN_CATEGORIES):
				category_correct[category] += int(matches[:, index].sum().item())
				predicted_classes[category].update(predictions[:, index].tolist())

			for prediction, label in zip(predictions.tolist(), labels.tolist()):
				pred_tokens = normalize_tokens_for_display(indices_to_tokens(prediction))
				true_tokens = normalize_tokens_for_display(indices_to_tokens(label))
				word_edit_total += edit_distance(true_tokens, pred_tokens)
				word_reference_total += len(true_tokens)
				true_chars = list(sentence_to_char_sequence(true_tokens))
				pred_chars = list(sentence_to_char_sequence(pred_tokens))
				char_edit_total += edit_distance(true_chars, pred_chars)
				char_reference_total += len(true_chars)

	count = max(total, 1)
	per_token_accuracy = {category: category_correct[category] / count for category in TOKEN_CATEGORIES}
	balanced_token_accuracy = float(
		np.prod([max(per_token_accuracy[category], 1e-12) for category in TOKEN_CATEGORIES])
		** (1.0 / len(TOKEN_CATEGORIES))
	)
	return Metrics(
		loss=total_loss / count,
		word_accuracy=word_correct / max(total * len(TOKEN_CATEGORIES), 1),
		balanced_token_accuracy=balanced_token_accuracy,
		sentence_accuracy=sentence_correct / count,
		wer=word_edit_total / max(word_reference_total, 1),
		cer=char_edit_total / max(char_reference_total, 1),
		inference_ms=inference_total / count,
		per_token_accuracy=per_token_accuracy,
		prediction_unique_counts={category: len(values) for category, values in predicted_classes.items()},
	)


def train_model(args):
	seed_everything(args.seed)
	device = torch.device("cpu")
	train_dataset = GridDataset(
		args.manifest,
		args.processed_dir,
		args.augmented_dir,
		include_augmented=args.include_augmented,
		split="train",
		limit=args.sample_limit,
		online_augmentation=getattr(args, "online_augmentation", False),
		sample_seed=args.seed,
	)
	val_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, include_augmented=False, split="val", limit=args.sample_limit, sample_seed=args.seed)
	test_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, include_augmented=False, split="test", limit=args.sample_limit, sample_seed=args.seed)

	for name, dataset in [("train", train_dataset), ("validation", val_dataset), ("test", test_dataset)]:
		if not dataset:
			raise ValueError(f"{name} dataset is empty; check the manifest and processed tensor paths")
		missing = len(dataset.missing_clean_tensors)
		missing_fraction = missing / max(dataset.expected_utterances, 1)
		print(f"{name}: expected={dataset.expected_utterances} loaded={len(dataset)} missing_clean={missing}")
		if missing_fraction > getattr(args, "max_missing_fraction", 0.05):
			raise ValueError(
				f"{name} is missing {missing_fraction:.1%} of clean tensors; "
				"regenerate preprocessing output or raise --max-missing-fraction explicitly"
			)
	print(f"samples: train={len(train_dataset)} val={len(val_dataset)} test={len(test_dataset)}")

	generator = torch.Generator().manual_seed(args.seed)
	loader_kwargs = {"batch_size": args.batch_size, "collate_fn": collate_batch, "num_workers": args.num_workers}
	train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **loader_kwargs)
	val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
	test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)


	model = VSRNet(
		grammar=GRAMMAR,
		encoder_chunk_size=getattr(args, "encoder_chunk_size", 0),
		checkpoint_encoder=getattr(args, "encoder_checkpointing", True),
		frontend_dropout=getattr(args, "frontend_dropout", 0.05),
		temporal_dropout=getattr(args, "temporal_dropout", 0.05),
		recurrent_dropout=getattr(args, "recurrent_dropout", 0.10),
		classifier_dropout=getattr(args, "classifier_dropout", 0.10),
	).to(device)
	optimizer = torch.optim.AdamW(optimizer_parameter_groups(model, args.weight_decay), lr=args.lr)
	scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
	criterion = nn.CrossEntropyLoss(label_smoothing=getattr(args, "label_smoothing", 0.0))
	best_val_loss = float("inf")
	best_val_word_accuracy = -1.0
	best_balanced_token_accuracy = -1.0
	best_val_sentence_accuracy = 0.0
	patience_left = args.patience
	collapse_epochs = 0
	resume_path = getattr(args, "resume", None)
	start_epoch = 1
	if resume_path is not None:
		resume_path = Path(resume_path)
		state = torch.load(resume_path, map_location=device)
		load_model_state(model, state["model_state"])
		optimizer.load_state_dict(state["optimizer_state"])
		scheduler.load_state_dict(state["scheduler_state"])
		start_epoch = int(state.get("epoch", 0)) + 1
		output_dir = resume_path.parent
		history_path = output_dir / "history.json"
		history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
		if history:
			best_val_loss = min(row["validation"]["loss"] for row in history)
			best_val_word_accuracy = max(row["validation"]["word_accuracy"] for row in history)
			best_balanced_token_accuracy = max(row["validation"]["balanced_token_accuracy"] for row in history)
			best_val_sentence_accuracy = max(
				row["validation"].get("sentence_accuracy", row["validation"].get("sequence_accuracy", 0.0))
				for row in history
			)
		print(f"resuming {resume_path} at epoch {start_epoch}")
	else:
		timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		output_dir = Path(args.output_dir) / timestamp
		output_dir.mkdir(parents=True, exist_ok=True)
		history = []
	print(
		f"memory settings: encoder_chunk_size={model.encoder_chunk_size} "
		f"encoder_checkpointing={model.checkpoint_encoder}"
	)

	for epoch in range(start_epoch, args.epochs + 1):
		model.train()
		running_loss = 0.0
		seen = 0
		train_word_correct = 0
		train_sentence_correct = 0
		train_category_correct = {category: 0 for category in TOKEN_CATEGORIES}
		for inputs, labels, lengths in train_loader:
			inputs = inputs.to(device)
			labels = labels.to(device)
			optimizer.zero_grad(set_to_none=True)
			logits = model(inputs, lengths)
			loss = multi_head_loss(logits, labels, criterion)
			loss.backward()
			nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
			optimizer.step()
			with torch.no_grad():
				matches = predictions_from_logits(logits) == labels
				train_word_correct += int(matches.sum().item())
				train_sentence_correct += int(matches.all(dim=1).sum().item())
				for index, category in enumerate(TOKEN_CATEGORIES):
					train_category_correct[category] += int(matches[:, index].sum().item())
			running_loss += float(loss.item()) * labels.size(0)
			seen += labels.size(0)
			del inputs, labels, logits, loss, matches

		train_loss = running_loss / max(seen, 1)
		train_word_accuracy = train_word_correct / max(seen * len(TOKEN_CATEGORIES), 1)
		train_sentence_accuracy = train_sentence_correct / max(seen, 1)
		backbone_gradient_norm = gradient_norm(model.encoder) + gradient_norm(model.motion) + gradient_norm(model.temporal)
		val_metrics = evaluate_model(model, val_loader, device, label_smoothing=getattr(args, "label_smoothing", 0.0))
		scheduler.step(val_metrics.loss)
		current_lr = optimizer.param_groups[0]["lr"]
		print(
			f"epoch {epoch}: train_loss={train_loss:.4f} train_word_acc={train_word_accuracy:.4f} "
			f"train_sentence_acc={train_sentence_accuracy:.4f} val_loss={val_metrics.loss:.4f} "
			f"val_word_acc={val_metrics.word_accuracy:.4f} val_balanced_acc={val_metrics.balanced_token_accuracy:.4f} "
			f"val_sentence_acc={val_metrics.sentence_accuracy:.4f} "
			f"val_wer={val_metrics.wer:.4f} lr={current_lr:.2e}"
		)
		print(
			"train_per_token_accuracy="
			+ str({category: train_category_correct[category] / max(seen, 1) for category in TOKEN_CATEGORIES})
		)
		print(f"val_per_token_accuracy={val_metrics.per_token_accuracy}")
		print(
			f"prediction_unique_counts={val_metrics.prediction_unique_counts} "
			f"backbone_gradient_norm={backbone_gradient_norm:.3e}"
		)
		history.append({
			"epoch": epoch,
			"learning_rate": current_lr,
			"train_loss": train_loss,
			"train_word_accuracy": train_word_accuracy,
			"train_sentence_accuracy": train_sentence_accuracy,
			"train_per_token_accuracy": {category: train_category_correct[category] / max(seen, 1) for category in TOKEN_CATEGORIES},
			"backbone_gradient_norm": backbone_gradient_norm,
			"validation": val_metrics.__dict__,
		})
		with open(output_dir / "history.json", "w", encoding="utf-8") as handle:
			json.dump(history, handle, indent=2)

		checkpoint = output_dir / "last.pt"
		payload = checkpoint_payload(model, optimizer, scheduler, epoch, args, val_metrics)
		torch.save(payload, checkpoint)

		if val_metrics.loss < best_val_loss - getattr(args, "min_delta", 1e-4):
			best_val_loss = val_metrics.loss
			patience_left = args.patience
			torch.save(payload, output_dir / "best_loss.pt")
		else:
			patience_left -= 1

		if val_metrics.word_accuracy > best_val_word_accuracy + getattr(args, "min_delta", 1e-4):
			best_val_word_accuracy = val_metrics.word_accuracy
			torch.save(payload, output_dir / "best_word_accuracy.pt")
		if val_metrics.sentence_accuracy > best_val_sentence_accuracy:
			best_val_sentence_accuracy = val_metrics.sentence_accuracy
			torch.save(payload, output_dir / "best_sentence_accuracy.pt")
		if val_metrics.balanced_token_accuracy > best_balanced_token_accuracy + getattr(args, "min_delta", 1e-4):
			best_balanced_token_accuracy = val_metrics.balanced_token_accuracy
			torch.save(payload, output_dir / "best.pt")
			torch.save(payload, output_dir / "best_balanced_accuracy.pt")

		chance_word_accuracy = sum(1.0 / size for size in GRAMMAR.category_sizes.values()) / len(TOKEN_CATEGORIES)
		collapsed = (
			all(count <= 1 for count in val_metrics.prediction_unique_counts.values())
			and val_metrics.word_accuracy <= chance_word_accuracy + getattr(args, "collapse_accuracy_margin", 0.02)
		)
		collapse_epochs = collapse_epochs + 1 if collapsed else 0
		if epoch >= getattr(args, "collapse_warmup_epochs", 4) and collapse_epochs >= getattr(args, "collapse_patience", 2):
			raise RuntimeError(
				"training collapsed to constant class-prior predictions; stop this run and inspect "
				"regularization, normalization, inputs, and backbone gradients"
			)
		if patience_left <= 0:
			print("early stopping triggered on validation loss")
			break

	best_path = output_dir / "best_balanced_accuracy.pt"
	if best_path.exists():
		state = torch.load(best_path, map_location=device)
		load_model_state(model, state["model_state"])

	test_metrics = evaluate_model(model, test_loader, device, label_smoothing=getattr(args, "label_smoothing", 0.0))
	metrics_path = output_dir / "metrics.json"
	metrics_payload = {
		**test_metrics.__dict__,
		"selected_checkpoint": str(best_path),
		"selection_metric": "validation_balanced_token_accuracy",
		"best_validation_word_accuracy": best_val_word_accuracy,
		"best_validation_balanced_token_accuracy": best_balanced_token_accuracy,
		"best_validation_sentence_accuracy": best_val_sentence_accuracy,
	}
	with open(metrics_path, "w", encoding="utf-8") as handle:
		json.dump(metrics_payload, handle, indent=2)

	print(
		f"test_loss={test_metrics.loss:.4f} word_accuracy={test_metrics.word_accuracy:.4f} "
		f"sentence_accuracy={test_metrics.sentence_accuracy:.4f} wer={test_metrics.wer:.4f} cer={test_metrics.cer:.4f} "
		f"inference_ms={test_metrics.inference_ms:.2f}"
	)
	print(f"per_token_accuracy={test_metrics.per_token_accuracy}")
	print(f"metrics written to {metrics_path}")


def parse_args():
	parser = argparse.ArgumentParser(description="Train and evaluate a CPU-only GRID VSR model.")
	parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
	parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
	parser.add_argument("--augmented-dir", type=Path, default=DEFAULT_AUGMENTED_DIR)
	parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
	parser.add_argument("--batch-size", type=int, default=2, help="Sequences per batch; use 1 or 2 on memory-constrained systems")
	parser.add_argument("--epochs", type=int, default=30)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--weight-decay", type=float, default=0.0)
	parser.add_argument("--grad-clip", type=float, default=5.0)
	parser.add_argument("--patience", type=int, default=6)
	parser.add_argument("--min-delta", type=float, default=1e-4, help="Minimum validation word-accuracy improvement")
	parser.add_argument("--label-smoothing", type=float, default=0.0)
	parser.add_argument("--online-augmentation", action=argparse.BooleanOptionalAction, default=False)
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers; keep 0 on Windows unless benchmarking")
	parser.add_argument("--encoder-chunk-size", type=int, default=0, help="Evaluation-only CNN chunk size; 0 means all frames. Training always uses the full frame batch for correct BatchNorm statistics")
	parser.add_argument("--encoder-checkpointing", action=argparse.BooleanOptionalAction, default=True, help="Recompute CNN activations during backward to reduce RAM usage")
	parser.add_argument("--frontend-dropout", type=float, default=0.05)
	parser.add_argument("--temporal-dropout", type=float, default=0.05)
	parser.add_argument("--recurrent-dropout", type=float, default=0.10)
	parser.add_argument("--classifier-dropout", type=float, default=0.10)
	parser.add_argument("--max-missing-fraction", type=float, default=0.05)
	parser.add_argument("--collapse-warmup-epochs", type=int, default=4)
	parser.add_argument("--collapse-patience", type=int, default=2)
	parser.add_argument("--collapse-accuracy-margin", type=float, default=0.02)
	parser.add_argument("--resume", type=Path, default=None, help="Continue an interrupted run from last.pt")
	parser.add_argument("--sample-limit", type=int, default=None, help="Optional cap on samples per split for smoke tests")
	parser.add_argument("--include-augmented", action="store_true", help="Mix augmented training tensors into the train split")
	return parser.parse_args()


def main():
	args = parse_args()
	train_model(args)


if __name__ == "__main__":
	main()
