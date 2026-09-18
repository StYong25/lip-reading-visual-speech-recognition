"""
Three-stage GRID experiment runner.

Runs the baseline clean-data experiment, the vulnerability check on the
augmented test set, and the robustness run trained with augmented samples
mixed into the training set.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from train_vsr import GRAMMAR, GridDataset, checkpoint_payload, collate_batch, evaluate_model, load_model_state, multi_head_loss, optimizer_parameter_groups, seed_everything
from grid_augmentation import AUGMENTATION_VERSION
from vsr_model import VSRNet


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT_DIR / "dataset" / "raw" / "grid_manifest.csv"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "dataset" / "processed_mediapipe_p25_trimmed"
DEFAULT_AUGMENTED_DIR = ROOT_DIR / "dataset" / "augmented_mediapipe_p25_trimmed"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "runs" / "experiments"


def _validation_metric_from_checkpoint(path, metric, default):
	if not path.exists():
		return default
	state = torch.load(path, map_location="cpu")
	return state.get("validation_metrics", {}).get(metric, default)


def joint_accuracy_score(metrics):
	"""Single robustness objective covering token balance and whole sentences."""
	return float((metrics.word_accuracy + metrics.balanced_token_accuracy + metrics.sentence_accuracy) / 3.0)


def fit_model(train_loader, val_loader, output_dir, args, resume_path=None, robustness_val_loader=None, init_checkpoint=None):
	if resume_path is not None and init_checkpoint is not None:
		raise ValueError("resume_path and init_checkpoint are mutually exclusive")
	device = torch.device("cpu")
	model = VSRNet(grammar=GRAMMAR).to(device)
	optimizer = torch.optim.AdamW(optimizer_parameter_groups(model, args.weight_decay), lr=args.lr)
	robustness_mode = robustness_val_loader is not None
	scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
		optimizer,
		mode="max" if robustness_mode else "min",
		factor=0.5,
		patience=2,
	)
	criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
	best_val_loss = float("inf")
	best_val_word_accuracy = -1.0
	best_balanced_token_accuracy = -1.0
	best_val_sentence_accuracy = -1.0
	best_joint_accuracy = -1.0
	patience_left = args.patience
	collapse_epochs = 0
	output_dir.mkdir(parents=True, exist_ok=True)
	history_path = output_dir / "history.json"
	history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
	start_epoch = 1
	if init_checkpoint is not None:
		if history:
			raise ValueError("--init-checkpoint requires a fresh robustness output directory")
		init_checkpoint = Path(init_checkpoint)
		if not init_checkpoint.exists():
			raise FileNotFoundError(f"initialization checkpoint not found: {init_checkpoint}")
		state = torch.load(init_checkpoint, map_location=device)
		load_model_state(model, state["model_state"])
		print(f"initialized model weights from {init_checkpoint}; optimizer and training state reset")

	if resume_path is not None:
		resume_path = Path(resume_path)
		if not resume_path.exists():
			raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
		if resume_path.parent.resolve() != output_dir.resolve():
			raise ValueError("resume checkpoint must be inside the selected robustness output directory")
		state = torch.load(resume_path, map_location=device)
		load_model_state(model, state["model_state"])
		optimizer.load_state_dict(state["optimizer_state"])
		checkpoint_scheduler = state.get("scheduler_state", {})
		if checkpoint_scheduler.get("mode") == scheduler.mode:
			scheduler.load_state_dict(checkpoint_scheduler)
		else:
			print("resetting scheduler because the checkpoint used a different monitoring objective")
		start_epoch = int(state.get("epoch", 0)) + 1

		training_state = state.get("training_state", {})
		best_val_loss = training_state.get(
			"best_val_loss",
			_validation_metric_from_checkpoint(output_dir / "best_loss.pt", "loss", float("inf")),
		)
		best_val_word_accuracy = training_state.get(
			"best_val_word_accuracy",
			_validation_metric_from_checkpoint(output_dir / "best_word_accuracy.pt", "word_accuracy", -1.0),
		)
		best_balanced_token_accuracy = training_state.get(
			"best_balanced_token_accuracy",
			_validation_metric_from_checkpoint(output_dir / "best_balanced_accuracy.pt", "balanced_token_accuracy", -1.0),
		)
		best_val_sentence_accuracy = training_state.get("best_val_sentence_accuracy", -1.0)
		best_joint_accuracy = training_state.get("best_joint_accuracy", -1.0)
		patience_left = int(training_state.get("patience_left", args.patience))
		collapse_epochs = int(training_state.get("collapse_epochs", 0))
		if robustness_mode and "best_joint_accuracy" not in training_state:
			patience_left = args.patience
		print(f"resuming {resume_path} at epoch {start_epoch}")

	for epoch in range(start_epoch, args.epochs + 1):
		model.train()
		running_loss = 0.0
		seen = 0
		for inputs, labels, lengths in train_loader:
			inputs = inputs.to(device)
			labels = labels.to(device)
			optimizer.zero_grad(set_to_none=True)
			logits = model(inputs, lengths)
			loss = multi_head_loss(logits, labels, criterion)
			loss.backward()
			nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
			optimizer.step()
			running_loss += float(loss.item()) * labels.size(0)
			seen += labels.size(0)

		train_loss = running_loss / max(seen, 1)
		clean_val_metrics = evaluate_model(model, val_loader, device, label_smoothing=args.label_smoothing)
		val_metrics = (
			evaluate_model(model, robustness_val_loader, device, label_smoothing=args.label_smoothing)
			if robustness_mode
			else clean_val_metrics
		)
		joint_score = joint_accuracy_score(val_metrics)
		scheduler.step(joint_score if robustness_mode else val_metrics.loss)
		print(
			f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_metrics.loss:.4f} "
			f"val_word_acc={val_metrics.word_accuracy:.4f} val_balanced_acc={val_metrics.balanced_token_accuracy:.4f} "
			f"val_sentence_acc={val_metrics.sentence_accuracy:.4f} joint_acc={joint_score:.4f}"
		)

		improved_loss = val_metrics.loss < best_val_loss
		improved_word_accuracy = val_metrics.word_accuracy > best_val_word_accuracy + args.min_delta
		improved_balanced_accuracy = val_metrics.balanced_token_accuracy > best_balanced_token_accuracy + args.min_delta
		improved_sentence_accuracy = val_metrics.sentence_accuracy > best_val_sentence_accuracy + args.min_delta
		improved_joint_accuracy = joint_score > best_joint_accuracy + args.min_delta
		if improved_loss:
			best_val_loss = val_metrics.loss
		if improved_joint_accuracy if robustness_mode else improved_loss:
			patience_left = args.patience
		else:
			patience_left -= 1
		if improved_word_accuracy:
			best_val_word_accuracy = val_metrics.word_accuracy
		if improved_balanced_accuracy:
			best_balanced_token_accuracy = val_metrics.balanced_token_accuracy
		if improved_sentence_accuracy:
			best_val_sentence_accuracy = val_metrics.sentence_accuracy
		if improved_joint_accuracy:
			best_joint_accuracy = joint_score
		chance_word_accuracy = sum(1.0 / size for size in GRAMMAR.category_sizes.values()) / len(GRAMMAR.category_sizes)
		collapsed = (
			all(count <= 1 for count in val_metrics.prediction_unique_counts.values())
			and val_metrics.word_accuracy <= chance_word_accuracy + 0.02
		)
		collapse_epochs = collapse_epochs + 1 if collapsed else 0

		history_row = {
			"epoch": epoch,
			"learning_rate": optimizer.param_groups[0]["lr"],
			"train_loss": train_loss,
			"validation": val_metrics.__dict__,
			"selection_score": joint_score if robustness_mode else None,
		}
		if robustness_mode:
			history_row["clean_validation"] = clean_val_metrics.__dict__
			history_row["robustness_validation"] = val_metrics.__dict__
		history.append(history_row)
		payload = checkpoint_payload(model, optimizer, scheduler, epoch, args, val_metrics)
		payload["clean_validation_metrics"] = clean_val_metrics.__dict__
		payload["selection_score"] = joint_score if robustness_mode else None
		payload["training_state"] = {
			"best_val_loss": best_val_loss,
			"best_val_word_accuracy": best_val_word_accuracy,
			"best_balanced_token_accuracy": best_balanced_token_accuracy,
			"best_val_sentence_accuracy": best_val_sentence_accuracy,
			"best_joint_accuracy": best_joint_accuracy,
			"patience_left": patience_left,
			"collapse_epochs": collapse_epochs,
			"monitor": "augmented_validation_joint_accuracy" if robustness_mode else "validation_loss",
		}
		torch.save(payload, output_dir / "last.pt")
		with history_path.open("w", encoding="utf-8") as handle:
			json.dump(history, handle, indent=2)
		if improved_loss:
			torch.save(payload, output_dir / "best_loss.pt")
		if improved_word_accuracy:
			torch.save(payload, output_dir / "best_word_accuracy.pt")
		if improved_balanced_accuracy:
			torch.save(payload, output_dir / "best.pt")
			torch.save(payload, output_dir / "best_balanced_accuracy.pt")
		if improved_sentence_accuracy:
			torch.save(payload, output_dir / "best_sentence_accuracy.pt")
		if improved_joint_accuracy:
			torch.save(payload, output_dir / "best_joint_accuracy.pt")
		if epoch >= 4 and collapse_epochs >= 2:
			raise RuntimeError(
				"training collapsed to constant class-prior predictions; lower the learning rate "
				"or initialize from a learned checkpoint before retrying"
			)
		if patience_left <= 0:
			monitor = "augmented validation joint accuracy" if robustness_mode else "validation loss"
			print(f"early stopping triggered on {monitor}")
			break

	best_path = output_dir / ("best_joint_accuracy.pt" if robustness_mode else "best_balanced_accuracy.pt")
	if best_path.exists():
		state = torch.load(best_path, map_location=device)
		load_model_state(model, state["model_state"])

	return model


def build_loader(dataset, batch_size, shuffle=False, num_workers=0, generator=None, sampler=None):
	if not dataset:
		raise ValueError("dataset is empty; check the manifest and tensor directories")
	return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle if sampler is None else False, sampler=sampler, collate_fn=collate_batch, num_workers=num_workers, generator=generator)


def clean_augmented_sampler(dataset, clean_fraction, generator):
	"""Sample clean and augmented examples at the requested aggregate ratio."""
	if not 0.0 < clean_fraction < 1.0:
		raise ValueError("clean training fraction must be between 0 and 1")
	clean_root = dataset.processed_dir.resolve()
	is_clean = [path.resolve().is_relative_to(clean_root) for path, _ in dataset.samples]
	clean_count = sum(is_clean)
	augmented_count = len(is_clean) - clean_count
	if clean_count == 0 or augmented_count == 0:
		raise ValueError("balanced robustness sampling requires both clean and augmented samples")
	weights = [
		clean_fraction / clean_count if clean else (1.0 - clean_fraction) / augmented_count
		for clean in is_clean
	]
	return WeightedRandomSampler(weights, num_samples=len(is_clean), replacement=True, generator=generator)


def write_metrics(path, payload):
	path.parent.mkdir(parents=True, exist_ok=True)
	with open(path, "w", encoding="utf-8") as handle:
		json.dump(payload, handle, indent=2)


def validate_augmentation_version(augmented_dir):
	manifest_path = Path(augmented_dir) / "_augmentation_manifest.json"
	if not manifest_path.exists():
		raise ValueError(f"no completed augmentation manifest found in {augmented_dir}; regenerate augmentations")
	with open(manifest_path, "r", encoding="utf-8") as handle:
		manifest = json.load(handle)
	version = manifest.get("augmentation_version")
	if version != AUGMENTATION_VERSION:
		raise ValueError(
			f"augmentation data uses version {version!r}, expected {AUGMENTATION_VERSION}; "
			"rerun grid_augmentation.py before robustness evaluation"
		)
	if not manifest.get("complete", False):
		raise ValueError("augmentation data is only a limited subset; regenerate it without --limit")


def load_baseline_checkpoint(checkpoint_path, device):
	checkpoint_path = Path(checkpoint_path)
	if not checkpoint_path.exists():
		raise FileNotFoundError(f"baseline checkpoint not found: {checkpoint_path}")
	state = torch.load(checkpoint_path, map_location=device)
	model = VSRNet(grammar=GRAMMAR).to(device)
	load_model_state(model, state["model_state"])
	model.eval()
	return model


def baseline_experiment(args):
	experiment_dir = Path(args.output_dir) / "baseline"
	train_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="train", limit=args.sample_limit, tensor_source="clean", online_augmentation=args.online_augmentation)
	val_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="val", limit=args.sample_limit, tensor_source="clean")
	test_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="test", limit=args.sample_limit, tensor_source="clean")
	generator = torch.Generator().manual_seed(args.seed)
	train_loader = build_loader(train_dataset, args.batch_size, shuffle=True, num_workers=args.num_workers, generator=generator)
	val_loader = build_loader(val_dataset, args.batch_size, num_workers=args.num_workers)
	test_loader = build_loader(test_dataset, args.batch_size, num_workers=args.num_workers)
	if args.baseline_checkpoint is not None:
		model = load_baseline_checkpoint(args.baseline_checkpoint, torch.device("cpu"))
		print(f"loaded baseline checkpoint {args.baseline_checkpoint}")
	else:
		model = fit_model(train_loader, val_loader, experiment_dir, args)
	metrics = evaluate_model(model, test_loader, torch.device("cpu"), label_smoothing=args.label_smoothing)
	payload = {
		**metrics.__dict__,
		"evaluated_checkpoint": str(args.baseline_checkpoint) if args.baseline_checkpoint is not None else str(experiment_dir / "best_balanced_accuracy.pt"),
	}
	write_metrics(experiment_dir / "metrics.json", payload)
	print(f"baseline metrics written to {experiment_dir / 'metrics.json'}")
	return model


def vulnerability_experiment(args, baseline_model=None):
	validate_augmentation_version(args.augmented_dir)
	experiment_dir = Path(args.output_dir) / "vulnerability"
	test_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="test", limit=args.sample_limit, tensor_source="augmented")
	test_loader = build_loader(test_dataset, args.batch_size, num_workers=args.num_workers)
	device = torch.device("cpu")
	model = baseline_model or VSRNet(grammar=GRAMMAR).to(device)
	if baseline_model is None:
		baseline_path = args.baseline_checkpoint or (Path(args.output_dir) / "baseline" / "best_balanced_accuracy.pt")
		model = load_baseline_checkpoint(baseline_path, device)
		print(f"loaded baseline checkpoint {baseline_path}")
	metrics = evaluate_model(model, test_loader, device, label_smoothing=args.label_smoothing)
	experiment_dir.mkdir(parents=True, exist_ok=True)
	payload = {
		**metrics.__dict__,
		"evaluated_checkpoint": str(args.baseline_checkpoint or (Path(args.output_dir) / "baseline" / "best_balanced_accuracy.pt")),
	}
	write_metrics(experiment_dir / "metrics.json", payload)
	print(f"vulnerability metrics written to {experiment_dir / 'metrics.json'}")


def robustness_experiment(args):
	validate_augmentation_version(args.augmented_dir)
	experiment_dir = Path(args.resume).parent if args.resume is not None else Path(args.output_dir) / "robustness"
	train_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="train", limit=args.sample_limit, tensor_source="clean", include_augmented=True, online_augmentation=args.online_augmentation)
	clean_val_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="val", limit=args.sample_limit, tensor_source="clean")
	robustness_val_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="val", limit=args.sample_limit, tensor_source="augmented")
	test_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="test", limit=args.sample_limit, tensor_source="augmented")
	generator = torch.Generator().manual_seed(args.seed)
	sampler = clean_augmented_sampler(train_dataset, args.clean_train_fraction, generator)
	train_loader = build_loader(train_dataset, args.batch_size, num_workers=args.num_workers, generator=generator, sampler=sampler)
	clean_val_loader = build_loader(clean_val_dataset, args.batch_size, num_workers=args.num_workers)
	robustness_val_loader = build_loader(robustness_val_dataset, args.batch_size, num_workers=args.num_workers)
	test_loader = build_loader(test_dataset, args.batch_size, num_workers=args.num_workers)
	model = fit_model(
		train_loader,
		clean_val_loader,
		experiment_dir,
		args,
		resume_path=args.resume,
		robustness_val_loader=robustness_val_loader,
		init_checkpoint=args.init_checkpoint,
	)
	metrics = evaluate_model(model, test_loader, torch.device("cpu"), label_smoothing=args.label_smoothing)
	payload = {
		**metrics.__dict__,
		"selected_checkpoint": str(experiment_dir / "best_joint_accuracy.pt"),
		"selection_metric": "mean_augmented_validation_word_balanced_sentence_accuracy",
	}
	write_metrics(experiment_dir / "metrics.json", payload)
	print(f"robustness metrics written to {experiment_dir / 'metrics.json'}")


def parse_args():
	parser = argparse.ArgumentParser(description="Run baseline, vulnerability, and robustness GRID experiments on CPU.")
	parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
	parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
	parser.add_argument("--augmented-dir", type=Path, default=DEFAULT_AUGMENTED_DIR)
	parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
	parser.add_argument("--baseline-checkpoint", type=Path, default=None, help="Existing clean-trained checkpoint used for baseline and vulnerability evaluation")
	parser.add_argument("--batch-size", type=int, default=2)
	parser.add_argument("--epochs", type=int, default=10)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--weight-decay", type=float, default=0.0)
	parser.add_argument("--grad-clip", type=float, default=5.0)
	parser.add_argument("--patience", type=int, default=3)
	parser.add_argument("--min-delta", type=float, default=1e-4)
	parser.add_argument("--label-smoothing", type=float, default=0.0)
	parser.add_argument("--online-augmentation", action=argparse.BooleanOptionalAction, default=False)
	parser.add_argument("--clean-train-fraction", type=float, default=0.5, help="Aggregate clean share when sampling robustness training data")
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--num-workers", type=int, default=0)
	parser.add_argument("--sample-limit", type=int, default=None, help="Optional cap on samples per split for smoke tests")
	parser.add_argument("--mode", choices=["baseline", "vulnerability", "robustness", "all"], default="all")
	parser.add_argument("--resume", type=Path, default=None, help="Continue robustness training from its last.pt checkpoint")
	parser.add_argument("--init-checkpoint", type=Path, default=None, help="Initialize robustness model weights while resetting optimizer and training state")
	return parser.parse_args()


def main():
	args = parse_args()
	if args.resume is not None and args.mode != "robustness":
		raise ValueError("--resume is only supported with --mode robustness")
	if args.init_checkpoint is not None and args.mode != "robustness":
		raise ValueError("--init-checkpoint is only supported with --mode robustness")
	if args.resume is not None and args.init_checkpoint is not None:
		raise ValueError("--resume and --init-checkpoint are mutually exclusive")
	seed_everything(args.seed)
	baseline_model = None
	if args.mode in {"baseline", "all"}:
		baseline_model = baseline_experiment(args)
	if args.mode in {"vulnerability", "all"}:
		vulnerability_experiment(args, baseline_model=baseline_model)
	if args.mode in {"robustness", "all"}:
		robustness_experiment(args)


if __name__ == "__main__":
	main()
