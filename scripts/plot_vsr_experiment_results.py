"""Create pandas comparison tables and charts from VSR experiment metrics."""

import argparse
import json
from pathlib import Path

try:
	import matplotlib

	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import pandas as pd
except ImportError as exc:
	raise SystemExit(
		"This report requires pandas and matplotlib. Install them with: "
		"python -m pip install pandas matplotlib"
	) from exc


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT_DIR / "runs" / "experiments"
EXPERIMENT_ORDER = ["baseline", "vulnerability", "robustness"]


def load_results(results_dir):
	"""Load every available experiment metrics.json into one DataFrame."""
	rows = []
	for experiment in EXPERIMENT_ORDER:
		metrics_path = Path(results_dir) / experiment / "metrics.json"
		if not metrics_path.exists():
			continue
		with open(metrics_path, "r", encoding="utf-8") as handle:
			metrics = json.load(handle)

		word_accuracy = metrics.get("word_accuracy")
		word_accuracy_source = "reported"
		if word_accuracy is None and metrics.get("wer") is not None:
			word_accuracy = 1.0 - float(metrics["wer"])
			word_accuracy_source = "derived as 1 - WER"

		character_accuracy = None
		if metrics.get("cer") is not None:
			character_accuracy = 1.0 - float(metrics["cer"])

		rows.append(
			{
				"experiment": experiment,
				"loss": metrics.get("loss"),
				"word_accuracy": word_accuracy,
				"word_accuracy_source": word_accuracy_source,
				"balanced_token_accuracy": metrics.get("balanced_token_accuracy"),
				"sentence_accuracy": metrics.get("sentence_accuracy", metrics.get("sequence_accuracy")),
				"character_accuracy": character_accuracy,
				"wer": metrics.get("wer"),
				"cer": metrics.get("cer"),
				"inference_ms": metrics.get("inference_ms"),
				"metrics_file": str(metrics_path.resolve()),
				"evaluated_checkpoint": metrics.get("evaluated_checkpoint"),
			}
		)

	if not rows:
		raise FileNotFoundError(f"no experiment metrics found below {Path(results_dir).resolve()}")
	return pd.DataFrame(rows).set_index("experiment").reindex(EXPERIMENT_ORDER).dropna(how="all")


def build_robustness_comparison(results):
	"""Compare robustness training against the augmented-data vulnerability result."""
	if "robustness" not in results.index or "vulnerability" not in results.index:
		return pd.DataFrame()

	metrics = [
		("word_accuracy", "Word accuracy", "higher is better"),
		("sentence_accuracy", "Sentence accuracy", "higher is better"),
		("character_accuracy", "Character accuracy", "higher is better"),
		("wer", "WER", "lower is better"),
		("cer", "CER", "lower is better"),
	]
	rows = []
	for column, label, direction in metrics:
		vulnerability = results.at["vulnerability", column]
		robustness = results.at["robustness", column]
		if pd.isna(vulnerability) or pd.isna(robustness):
			continue
		delta = float(robustness) - float(vulnerability)
		improvement = delta if direction == "higher is better" else -delta
		rows.append(
			{
				"metric": label,
				"direction": direction,
				"vulnerability": float(vulnerability),
				"robustness": float(robustness),
				"robustness_minus_vulnerability": delta,
				"improvement": improvement,
			}
		)
	return pd.DataFrame(rows).set_index("metric")


def add_percent_labels(axis):
	for container in axis.containers:
		axis.bar_label(container, fmt="%.1f", padding=2, fontsize=8)


def plot_results(results, output_path, dpi):
	plot_frame = results.copy()
	plot_frame.index = plot_frame.index.str.title()

	accuracy_columns = [
		column
		for column in ["word_accuracy", "balanced_token_accuracy", "sentence_accuracy", "character_accuracy"]
		if plot_frame[column].notna().any()
	]
	error_columns = [column for column in ["wer", "cer"] if plot_frame[column].notna().any()]
	accuracy_labels = {
		"word_accuracy": "Word accuracy",
		"balanced_token_accuracy": "Balanced token accuracy",
		"sentence_accuracy": "Sentence accuracy",
		"character_accuracy": "Character accuracy (1 - CER)",
	}
	word_sources = set(plot_frame["word_accuracy_source"].dropna())
	if word_sources == {"derived as 1 - WER"}:
		accuracy_labels["word_accuracy"] = "Word accuracy (1 - WER)"
	elif "derived as 1 - WER" in word_sources:
		accuracy_labels["word_accuracy"] = "Word accuracy (reported / 1 - WER)"
	error_labels = {"wer": "WER", "cer": "CER"}

	figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
	accuracy = plot_frame[accuracy_columns].rename(columns=accuracy_labels).mul(100)
	accuracy.plot(kind="bar", ax=axes[0], width=0.8)
	axes[0].set_title("Accuracy comparison (higher is better)")
	axes[0].set_ylabel("Percent (%)")
	axes[0].set_xlabel("")
	axes[0].set_ylim(0, max(100, float(accuracy.max().max()) * 1.18))
	axes[0].tick_params(axis="x", rotation=0)
	add_percent_labels(axes[0])

	errors = plot_frame[error_columns].rename(columns=error_labels).mul(100)
	errors.plot(kind="bar", ax=axes[1], width=0.7, color=["#d95f02", "#7570b3"][: len(error_columns)])
	axes[1].set_title("Error-rate comparison (lower is better)")
	axes[1].set_ylabel("Percent (%)")
	axes[1].set_xlabel("")
	axes[1].set_ylim(0, max(100, float(errors.max().max()) * 1.18))
	axes[1].tick_params(axis="x", rotation=0)
	add_percent_labels(axes[1])

	figure.suptitle("VSR baseline, vulnerability, and robustness results", fontsize=15)
	figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
	plt.close(figure)


def parse_args():
	parser = argparse.ArgumentParser(description="Generate pandas tables and charts from VSR experiment metrics.")
	parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
	parser.add_argument("--output-dir", type=Path, default=None)
	parser.add_argument("--dpi", type=int, default=180)
	return parser.parse_args()


def main():
	args = parse_args()
	output_dir = args.output_dir or args.results_dir / "report"
	output_dir.mkdir(parents=True, exist_ok=True)

	results = load_results(args.results_dir)
	comparison = build_robustness_comparison(results)
	results_path = output_dir / "experiment_metrics.csv"
	comparison_path = output_dir / "robustness_comparison.csv"
	chart_path = output_dir / "experiment_comparison.png"
	results.to_csv(results_path, float_format="%.6f")
	comparison.to_csv(comparison_path, float_format="%.6f")
	plot_results(results, chart_path, args.dpi)

	display_columns = ["word_accuracy", "sentence_accuracy", "character_accuracy", "wer", "cer"]
	print("\nExperiment results (%):")
	print(results[display_columns].mul(100).round(2).to_string())
	if not comparison.empty:
		print("\nRobustness versus vulnerability (percentage-point improvement; positive is better):")
		print(comparison[["improvement"]].mul(100).round(2).to_string())
	print(f"\nMetrics table: {results_path}")
	print(f"Robustness comparison: {comparison_path}")
	print(f"Chart: {chart_path}")


if __name__ == "__main__":
	main()
