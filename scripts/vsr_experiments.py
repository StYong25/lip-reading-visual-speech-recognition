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
from torch.utils.data import DataLoader

from train_vsr import GRAMMAR, GridDataset, collate_batch, evaluate_model
from vsr_model import VSRNet


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT_DIR / "dataset" / "raw" / "grid_manifest.csv"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "dataset" / "processed"
DEFAULT_AUGMENTED_DIR = ROOT_DIR / "dataset" / "augmented"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "runs" / "experiments"


def fit_model(train_loader, val_loader, output_dir, epochs, lr, patience):
	device = torch.device("cpu")
	model = VSRNet(grammar=GRAMMAR).to(device)
	optimizer = torch.optim.Adam(model.parameters(), lr=lr)
	criterion = nn.CrossEntropyLoss()
	best_val_loss = float("inf")
	patience_left = patience
	output_dir.mkdir(parents=True, exist_ok=True)

	for epoch in range(1, epochs + 1):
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

		torch.save({"model_state": model.state_dict(), "epoch": epoch}, output_dir / "last.pt")
		if val_metrics.loss < best_val_loss:
			best_val_loss = val_metrics.loss
			patience_left = patience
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

	return model


def build_loader(dataset, batch_size, shuffle=False):
	return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_batch)


def write_metrics(path, payload):
	path.parent.mkdir(parents=True, exist_ok=True)
	with open(path, "w", encoding="utf-8") as handle:
		json.dump(payload, handle, indent=2)


def baseline_experiment(args):
	experiment_dir = Path(args.output_dir) / "baseline"
	train_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="train", limit=args.sample_limit, tensor_source="clean")
	val_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="val", limit=args.sample_limit, tensor_source="clean")
	test_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="test", limit=args.sample_limit, tensor_source="clean")
	train_loader = build_loader(train_dataset, args.batch_size, shuffle=True)
	val_loader = build_loader(val_dataset, args.batch_size)
	test_loader = build_loader(test_dataset, args.batch_size)
	model = fit_model(train_loader, val_loader, experiment_dir, args.epochs, args.lr, args.patience)
	metrics = evaluate_model(model, test_loader, torch.device("cpu"))
	write_metrics(experiment_dir / "metrics.json", metrics.__dict__)
	print(f"baseline metrics written to {experiment_dir / 'metrics.json'}")
	return model


def vulnerability_experiment(args, baseline_model=None):
	experiment_dir = Path(args.output_dir) / "vulnerability"
	test_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="test", limit=args.sample_limit, tensor_source="augmented")
	test_loader = build_loader(test_dataset, args.batch_size)
	device = torch.device("cpu")
	model = baseline_model or VSRNet(grammar=GRAMMAR).to(device)
	if baseline_model is None:
		baseline_path = Path(args.output_dir) / "baseline" / "best.pt"
		if baseline_path.exists():
			state = torch.load(baseline_path, map_location=device)
			model.load_state_dict(state["model_state"])
	metrics = evaluate_model(model, test_loader, device)
	experiment_dir.mkdir(parents=True, exist_ok=True)
	write_metrics(experiment_dir / "metrics.json", metrics.__dict__)
	print(f"vulnerability metrics written to {experiment_dir / 'metrics.json'}")


def robustness_experiment(args):
	experiment_dir = Path(args.output_dir) / "robustness"
	train_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="train", limit=args.sample_limit, tensor_source="clean", include_augmented=True)
	val_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="val", limit=args.sample_limit, tensor_source="clean")
	test_dataset = GridDataset(args.manifest, args.processed_dir, args.augmented_dir, split="test", limit=args.sample_limit, tensor_source="augmented")
	train_loader = build_loader(train_dataset, args.batch_size, shuffle=True)
	val_loader = build_loader(val_dataset, args.batch_size)
	test_loader = build_loader(test_dataset, args.batch_size)
	model = fit_model(train_loader, val_loader, experiment_dir, args.epochs, args.lr, args.patience)
	metrics = evaluate_model(model, test_loader, torch.device("cpu"))
	write_metrics(experiment_dir / "metrics.json", metrics.__dict__)
	print(f"robustness metrics written to {experiment_dir / 'metrics.json'}")


def parse_args():
	parser = argparse.ArgumentParser(description="Run baseline, vulnerability, and robustness GRID experiments on CPU.")
	parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
	parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
	parser.add_argument("--augmented-dir", type=Path, default=DEFAULT_AUGMENTED_DIR)
	parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
	parser.add_argument("--batch-size", type=int, default=4)
	parser.add_argument("--epochs", type=int, default=10)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--patience", type=int, default=3)
	parser.add_argument("--sample-limit", type=int, default=None, help="Optional cap on samples per split for smoke tests")
	parser.add_argument("--mode", choices=["baseline", "vulnerability", "robustness", "all"], default="all")
	return parser.parse_args()


def main():
	args = parse_args()
	baseline_model = None
	if args.mode in {"baseline", "all"}:
		baseline_model = baseline_experiment(args)
	if args.mode in {"vulnerability", "all"}:
		vulnerability_experiment(args, baseline_model=baseline_model)
	if args.mode in {"robustness", "all"}:
		robustness_experiment(args)


if __name__ == "__main__":
	main()