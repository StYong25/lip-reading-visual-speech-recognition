"""Run the final test-only VSR checkpoint evaluation matrix.

The script performs no training and never reads the validation split. It saves
one prediction CSV and one metrics JSON file per evaluation, plus consolidated
CSV and Markdown tables suitable for project reporting.
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_vsr import (
	DEFAULT_AUGMENTED_DIR,
	DEFAULT_MANIFEST,
	DEFAULT_PROCESSED_DIR,
	GRAMMAR,
	TOKEN_CATEGORIES,
	GridDataset,
	collate_batch,
	edit_distance,
	indices_to_tokens,
	load_model_state,
	multi_head_loss,
	normalize_tokens_for_display,
	seed_everything,
	sentence_to_char_sequence,
)
from vsr_model import VSRNet


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE_CHECKPOINT = ROOT_DIR / "runs" / "vsr" / "20260824_025043" / "best_balanced_accuracy.pt"
DEFAULT_ROBUSTNESS_CHECKPOINT = ROOT_DIR / "runs" / "experiments_fixed" / "robustness" / "best_joint_accuracy.pt"
DEFAULT_OUTPUT_ROOT = ROOT_DIR / "runs" / "evaluation_reruns"


class DatasetWithPaths(Dataset):
	def __init__(self, dataset):
		self.dataset = dataset

	def __len__(self):
		return len(self.dataset)

	def __getitem__(self, index):
		tensor, label = self.dataset[index]
		path, _ = self.dataset.samples[index]
		return tensor, label, str(path)


def collate_with_paths(batch):
	inputs, labels, lengths = collate_batch([(tensor, label) for tensor, label, _ in batch])
	return inputs, labels, lengths, [path for _, _, path in batch]


def degradation_from_path(path):
	stem = Path(path).stem
	for variant in ("blur", "dim", "noise"):
		if stem.endswith(f"_{variant}"):
			return variant
	return "clean"


def utterance_id_from_path(path):
	stem = Path(path).stem
	for variant in ("blur", "dim", "noise"):
		suffix = f"_{variant}"
		if stem.endswith(suffix):
			return stem[: -len(suffix)]
	return stem


def load_checkpoint_model(checkpoint_path, device, encoder_chunk_size):
	checkpoint_path = Path(checkpoint_path)
	if not checkpoint_path.exists():
		raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
	state = torch.load(checkpoint_path, map_location=device)
	model = VSRNet(grammar=GRAMMAR).to(device)
	load_model_state(model, state["model_state"])
	model.encoder_chunk_size = encoder_chunk_size
	model.eval()
	return model, state


def evaluate_and_save_predictions(model, loader, device, evaluation_name, checkpoint_path, output_dir):
	criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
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
	inference_total_ms = 0.0
	prediction_rows = []
	utterance_ids = set()

	with torch.inference_mode():
		for inputs, labels, lengths, paths in loader:
			inputs = inputs.to(device)
			labels = labels.to(device)
			start = time.perf_counter()
			logits = model(inputs, lengths)
			inference_total_ms += (time.perf_counter() - start) * 1000.0

			loss = multi_head_loss(logits, labels, criterion)
			batch_size = labels.size(0)
			total_loss += float(loss.item()) * batch_size
			predictions = torch.stack(
				[torch.argmax(logits[category], dim=1) for category in TOKEN_CATEGORIES],
				dim=1,
			)
			matches = predictions == labels
			word_correct += int(matches.sum().item())
			sentence_correct += int(matches.all(dim=1).sum().item())
			total += batch_size
			for index, category in enumerate(TOKEN_CATEGORIES):
				category_correct[category] += int(matches[:, index].sum().item())
				predicted_classes[category].update(predictions[:, index].tolist())

			for path, prediction, label, sample_matches in zip(
				paths,
				predictions.tolist(),
				labels.tolist(),
				matches.tolist(),
			):
				predicted_tokens = normalize_tokens_for_display(indices_to_tokens(prediction))
				true_tokens = normalize_tokens_for_display(indices_to_tokens(label))
				word_distance = edit_distance(true_tokens, predicted_tokens)
				true_characters = list(sentence_to_char_sequence(true_tokens))
				predicted_characters = list(sentence_to_char_sequence(predicted_tokens))
				character_distance = edit_distance(true_characters, predicted_characters)
				word_edit_total += word_distance
				word_reference_total += len(true_tokens)
				char_edit_total += character_distance
				char_reference_total += len(true_characters)
				utterance_id = utterance_id_from_path(path)
				utterance_ids.add(utterance_id)

				row = {
					"evaluation": evaluation_name,
					"tensor_path": path,
					"utterance_id": utterance_id,
					"degradation": degradation_from_path(path),
					"true_sentence": " ".join(true_tokens),
					"predicted_sentence": " ".join(predicted_tokens),
					"correct_tokens": sum(sample_matches),
					"word_errors": word_distance,
					"character_errors": character_distance,
					"sentence_correct": int(all(sample_matches)),
				}
				for index, category in enumerate(TOKEN_CATEGORIES):
					row[f"true_{category}"] = true_tokens[index]
					row[f"predicted_{category}"] = predicted_tokens[index]
					row[f"{category}_correct"] = int(sample_matches[index])
				prediction_rows.append(row)

	count = max(total, 1)
	per_token_accuracy = {category: category_correct[category] / count for category in TOKEN_CATEGORIES}
	balanced_token_accuracy = float(
		np.prod([max(per_token_accuracy[category], 1e-12) for category in TOKEN_CATEGORIES])
		** (1.0 / len(TOKEN_CATEGORIES))
	)
	metrics = {
		"evaluation": evaluation_name,
		"checkpoint": str(Path(checkpoint_path).resolve()),
		"sample_count": total,
		"unique_utterance_count": len(utterance_ids),
		"loss": total_loss / count,
		"word_accuracy": word_correct / max(total * len(TOKEN_CATEGORIES), 1),
		"balanced_token_accuracy": balanced_token_accuracy,
		"sentence_accuracy": sentence_correct / count,
		"wer": word_edit_total / max(word_reference_total, 1),
		"cer": char_edit_total / max(char_reference_total, 1),
		"inference_ms": inference_total_ms / count,
		"per_token_accuracy": per_token_accuracy,
		"per_token_correct": category_correct,
		"prediction_unique_counts": {
			category: len(values) for category, values in predicted_classes.items()
		},
	}

	output_dir.mkdir(parents=True, exist_ok=True)
	predictions_path = output_dir / "predictions.csv"
	with predictions_path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
		writer.writeheader()
		writer.writerows(prediction_rows)
	with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
		json.dump(metrics, handle, indent=2)
	return metrics, predictions_path


def write_summary_tables(results, output_dir, run_metadata):
	summary_fields = [
		"evaluation",
		"sample_count",
		"unique_utterance_count",
		"loss",
		"word_accuracy",
		"balanced_token_accuracy",
		"sentence_accuracy",
		"wer",
		"cer",
		"inference_ms",
		"checkpoint",
	]
	with (output_dir / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=summary_fields)
		writer.writeheader()
		writer.writerows([{field: result[field] for field in summary_fields} for result in results])

	per_head_rows = []
	for result in results:
		for category in TOKEN_CATEGORIES:
			per_head_rows.append({
				"evaluation": result["evaluation"],
				"category": category,
				"correct": result["per_token_correct"][category],
				"total": result["sample_count"],
				"accuracy": result["per_token_accuracy"][category],
				"predicted_unique_classes": result["prediction_unique_counts"][category],
			})
	with (output_dir / "per_head_accuracy.csv").open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=list(per_head_rows[0]))
		writer.writeheader()
		writer.writerows(per_head_rows)

	by_name = {result["evaluation"]: result for result in results}
	def metric_row(result):
		return (
			f"| {result['evaluation']} | {result['sample_count']:,} | "
			f"{result['word_accuracy'] * 100:.2f}% | {result['balanced_token_accuracy'] * 100:.2f}% | "
			f"{result['sentence_accuracy'] * 100:.2f}% | {result['wer'] * 100:.2f}% | "
			f"{result['cer'] * 100:.2f}% | {result['inference_ms']:.2f} ms |"
		)

	header = "| Evaluation | Samples | Word accuracy | Balanced accuracy | Sentence accuracy | WER | CER | Inference/sample |\n|---|---:|---:|---:|---:|---:|---:|---:|"
	sections = [
		("1. Baseline checkpoint on clean test set", [by_name["baseline_clean"]]),
		("2. Baseline checkpoint by degradation", [by_name[name] for name in ("baseline_blur", "baseline_dim", "baseline_noise")]),
		("3. Robustness checkpoint on combined augmented test set", [by_name["robustness_augmented"]]),
		("4. Robustness checkpoint on clean test set", [by_name["robustness_clean"]]),
	]
	markdown = ["# VSR checkpoint evaluation reruns", ""]
	for title, section_results in sections:
		markdown.extend([f"## {title}", "", header])
		markdown.extend(metric_row(result) for result in section_results)
		markdown.append("")
	markdown.extend([
		"## Execution metadata",
		"",
		f"- Baseline checkpoint: `{run_metadata['baseline_checkpoint']}`",
		f"- Robustness checkpoint: `{run_metadata['robustness_checkpoint']}`",
		f"- Batch size: {run_metadata['batch_size']}",
		f"- PyTorch CPU threads: {run_metadata['torch_threads']}",
		f"- Evaluation-only CNN chunk size: {run_metadata['encoder_chunk_size']}",
		"- Split: held-out `test` only",
		"- Label smoothing during evaluation: 0.0",
		"",
	])
	(output_dir / "evaluation_tables.md").write_text("\n".join(markdown), encoding="utf-8")
	with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
		json.dump(run_metadata, handle, indent=2)


def parse_args():
	parser = argparse.ArgumentParser(description="Run the prescribed test-only VSR checkpoint evaluations.")
	parser.add_argument("--baseline-checkpoint", type=Path, default=DEFAULT_BASELINE_CHECKPOINT)
	parser.add_argument("--robustness-checkpoint", type=Path, default=DEFAULT_ROBUSTNESS_CHECKPOINT)
	parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
	parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
	parser.add_argument("--augmented-dir", type=Path, default=DEFAULT_AUGMENTED_DIR)
	parser.add_argument("--output-dir", type=Path, default=None)
	parser.add_argument("--batch-size", type=int, default=2)
	parser.add_argument("--num-workers", type=int, default=0)
	parser.add_argument("--torch-threads", type=int, default=1)
	parser.add_argument("--encoder-chunk-size", type=int, default=128)
	parser.add_argument("--seed", type=int, default=42)
	return parser.parse_args()


def main():
	args = parse_args()
	if args.batch_size < 1 or args.torch_threads < 1 or args.encoder_chunk_size < 0:
		raise ValueError("batch size and thread count must be positive; chunk size cannot be negative")
	seed_everything(args.seed)
	torch.set_num_threads(args.torch_threads)
	torch.set_num_interop_threads(1)
	device = torch.device("cpu")
	output_dir = args.output_dir or DEFAULT_OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
	output_dir.mkdir(parents=True, exist_ok=False)

	baseline_model, baseline_state = load_checkpoint_model(args.baseline_checkpoint, device, args.encoder_chunk_size)
	robustness_model, robustness_state = load_checkpoint_model(args.robustness_checkpoint, device, args.encoder_chunk_size)
	specifications = [
		("baseline_clean", baseline_model, args.baseline_checkpoint, "clean", "all"),
		("baseline_blur", baseline_model, args.baseline_checkpoint, "augmented", "blur"),
		("baseline_dim", baseline_model, args.baseline_checkpoint, "augmented", "dim"),
		("baseline_noise", baseline_model, args.baseline_checkpoint, "augmented", "noise"),
		("robustness_augmented", robustness_model, args.robustness_checkpoint, "augmented", "all"),
		("robustness_clean", robustness_model, args.robustness_checkpoint, "clean", "all"),
	]
	results = []
	for evaluation_name, model, checkpoint_path, tensor_source, augmented_variant in specifications:
		dataset = GridDataset(
			args.manifest,
			args.processed_dir,
			args.augmented_dir,
			split="test",
			tensor_source=tensor_source,
			augmented_variant=augmented_variant,
			online_augmentation=False,
			sample_seed=args.seed,
		)
		loader = DataLoader(
			DatasetWithPaths(dataset),
			batch_size=args.batch_size,
			shuffle=False,
			collate_fn=collate_with_paths,
			num_workers=args.num_workers,
		)
		metrics, predictions_path = evaluate_and_save_predictions(
			model,
			loader,
			device,
			evaluation_name,
			checkpoint_path,
			output_dir / evaluation_name,
		)
		results.append(metrics)
		print(
			f"completed {evaluation_name}: samples={metrics['sample_count']} "
			f"word_accuracy={metrics['word_accuracy']:.6f} "
			f"predictions={predictions_path}",
			flush=True,
		)

	run_metadata = {
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"baseline_checkpoint": str(Path(args.baseline_checkpoint).resolve()),
		"baseline_checkpoint_epoch": baseline_state.get("epoch"),
		"robustness_checkpoint": str(Path(args.robustness_checkpoint).resolve()),
		"robustness_checkpoint_epoch": robustness_state.get("epoch"),
		"manifest": str(Path(args.manifest).resolve()),
		"processed_dir": str(Path(args.processed_dir).resolve()),
		"augmented_dir": str(Path(args.augmented_dir).resolve()),
		"batch_size": args.batch_size,
		"num_workers": args.num_workers,
		"torch_threads": args.torch_threads,
		"encoder_chunk_size": args.encoder_chunk_size,
		"seed": args.seed,
		"device": "cpu",
		"evaluations": [name for name, *_ in specifications],
	}
	write_summary_tables(results, output_dir, run_metadata)
	print(f"all evaluation tables written to {output_dir}")


if __name__ == "__main__":
	main()
