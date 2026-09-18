"""CPU-friendly spatial-temporal VSR model for the fixed GRID grammar."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.checkpoint import checkpoint


TOKEN_CATEGORIES = ("command", "color", "preposition", "letter", "digit", "adverb")


@dataclass(frozen=True)
class GrammarConfig:
	command_size: int = 4
	color_size: int = 4
	preposition_size: int = 4
	letter_size: int = 25
	digit_size: int = 10
	adverb_size: int = 4

	@property
	def class_count(self):
		return (
			self.command_size
			* self.color_size
			* self.preposition_size
			* self.letter_size
			* self.digit_size
			* self.adverb_size
		)

	@property
	def category_sizes(self):
		return {
			"command": self.command_size,
			"color": self.color_size,
			"preposition": self.preposition_size,
			"letter": self.letter_size,
			"digit": self.digit_size,
			"adverb": self.adverb_size,
		}


class DepthwiseSeparableBlock(nn.Module):
	def __init__(self, in_channels, out_channels, stride=1):
		super().__init__()
		self.block = nn.Sequential(
			nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False),
			nn.BatchNorm2d(in_channels),
			nn.ReLU(inplace=True),
			nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
			nn.BatchNorm2d(out_channels),
			nn.ReLU(inplace=True),
		)

	def forward(self, x):
		return self.block(x)


class SpatialEncoder(nn.Module):
	def __init__(self, in_channels=1, feature_dim=128, dropout=0.05):
		super().__init__()
		self.net = nn.Sequential(
			nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1, bias=False),
			nn.BatchNorm2d(16),
			nn.ReLU(inplace=True),
			DepthwiseSeparableBlock(16, 32, stride=2),
			DepthwiseSeparableBlock(32, 64, stride=2),
			DepthwiseSeparableBlock(64, 96, stride=2),
			DepthwiseSeparableBlock(96, feature_dim, stride=1),
			nn.AdaptiveAvgPool2d((2, 2)),
			nn.Flatten(start_dim=1),
			nn.Linear(feature_dim * 4, feature_dim),
			nn.LayerNorm(feature_dim),
			nn.ReLU(inplace=True),
			nn.Dropout(p=dropout),
		)

	def forward(self, x):
		return self.net(x)


class TemporalConvBlock(nn.Module):
	"""Learn short lip-motion patterns before recurrent sequence modelling."""

	def __init__(self, feature_dim, kernel_size=5, dropout=0.05):
		super().__init__()
		padding = kernel_size // 2
		self.net = nn.Sequential(
			nn.Conv1d(
				feature_dim,
				feature_dim,
				kernel_size=kernel_size,
				padding=padding,
				groups=feature_dim,
				bias=False,
			),
			nn.BatchNorm1d(feature_dim),
			nn.GELU(),
			nn.Conv1d(feature_dim, feature_dim, kernel_size=1, bias=False),
			nn.BatchNorm1d(feature_dim),
			nn.Dropout(p=dropout),
		)

	def forward(self, x):
		residual = x
		x = self.net(x.transpose(1, 2)).transpose(1, 2)
		return torch.nn.functional.gelu(x + residual)


class TemporalAttention(nn.Module):
	def __init__(self, input_dim, attention_dim):
		super().__init__()
		self.score = nn.Sequential(
			nn.Linear(input_dim, attention_dim),
			nn.Tanh(),
			nn.Linear(attention_dim, 1, bias=False),
		)

	def forward(self, sequence, valid_mask, position_prior):
		scores = self.score(sequence).squeeze(-1) + position_prior
		scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
		weights = torch.softmax(scores, dim=1)
		context = torch.bmm(weights.unsqueeze(1), sequence).squeeze(1)
		return context, weights


class VSRNet(nn.Module):
	def __init__(
		self,
		feature_dim=128,
		lstm_hidden=256,
		lstm_layers=2,
		grammar=None,
		attention_sigma=0.18,
		encoder_chunk_size=0,
		checkpoint_encoder=True,
		frontend_dropout=0.05,
		temporal_dropout=0.05,
		recurrent_dropout=0.10,
		classifier_dropout=0.10,
	):
		super().__init__()
		if encoder_chunk_size < 0:
			raise ValueError("encoder_chunk_size cannot be negative")
		self.grammar = grammar or GrammarConfig()
		self.attention_sigma = attention_sigma
		self.encoder_chunk_size = encoder_chunk_size
		self.checkpoint_encoder = checkpoint_encoder
		self.encoder = SpatialEncoder(in_channels=1, feature_dim=feature_dim, dropout=frontend_dropout)
		self.motion = TemporalConvBlock(feature_dim, dropout=temporal_dropout)
		self.temporal = nn.GRU(
			input_size=feature_dim,
			hidden_size=lstm_hidden,
			num_layers=lstm_layers,
			batch_first=True,
			bidirectional=True,
			dropout=recurrent_dropout if lstm_layers > 1 else 0.0,
		)
		temporal_dim = lstm_hidden * 2
		self.dropout = nn.Dropout(p=classifier_dropout)
		self.attention = nn.ModuleDict({
			category: TemporalAttention(temporal_dim, max(lstm_hidden // 2, 32))
			for category in TOKEN_CATEGORIES
		})
		self.classifiers = nn.ModuleDict({
			category: nn.Sequential(
				nn.LayerNorm(temporal_dim),
				nn.Linear(temporal_dim, size),
			)
			for category, size in self.grammar.category_sizes.items()
		})
		self.register_buffer(
			"attention_centers",
			torch.linspace(0.5 / len(TOKEN_CATEGORIES), 1.0 - 0.5 / len(TOKEN_CATEGORIES), len(TOKEN_CATEGORIES)),
			persistent=True,
		)

	@contextmanager
	def _without_batch_norm_updates(self):
		"""Prevent checkpoint recomputation from updating running stats twice."""
		batch_norm_layers = [
			module
			for module in self.encoder.modules()
			if isinstance(module, nn.modules.batchnorm._BatchNorm)
		]
		momentums = [module.momentum for module in batch_norm_layers]
		try:
			for module in batch_norm_layers:
				module.momentum = 0.0
			yield
		finally:
			for module, momentum in zip(batch_norm_layers, momentums):
				module.momentum = momentum

	def _checkpoint_contexts(self):
		return nullcontext(), self._without_batch_norm_updates()

	def _encode_frames(self, frames):
		"""Encode frames while keeping training BatchNorm statistics representative."""
		# Splitting sample-major video frames makes every BatchNorm update see a
		# short, highly correlated part of one utterance. During training, keep the
		# complete logical frame batch together; activation checkpointing still
		# avoids retaining the encoder graph for backward.
		if self.training or not self.encoder_chunk_size:
			frame_chunks = (frames,)
		else:
			frame_chunks = frames.split(self.encoder_chunk_size, dim=0)
		encoded_chunks = []
		for frame_chunk in frame_chunks:
			if self.training and self.checkpoint_encoder and torch.is_grad_enabled():
				features = checkpoint(
					self.encoder,
					frame_chunk,
					use_reentrant=False,
					context_fn=self._checkpoint_contexts,
				)
			else:
				features = self.encoder(frame_chunk)
			encoded_chunks.append(features)
		return torch.cat(encoded_chunks, dim=0)

	def forward(self, x, lengths=None, return_attention=False):
		if x.ndim != 5:
			raise ValueError(f"expected input shaped [batch, time, channels, height, width], got {tuple(x.shape)}")
		batch_size, time_steps, channels, height, width = x.shape
		x = x.reshape(batch_size * time_steps, channels, height, width)
		frame_features = self._encode_frames(x)
		frame_features = frame_features.reshape(batch_size, time_steps, -1)

		if lengths is None:
			lengths = torch.full((batch_size,), time_steps, dtype=torch.long)
		else:
			lengths = torch.as_tensor(lengths, dtype=torch.long)
			if lengths.numel() != batch_size:
				raise ValueError(f"expected {batch_size} sequence lengths, got {lengths.numel()}")
			if torch.any(lengths < 1) or torch.any(lengths > time_steps):
				raise ValueError(f"sequence lengths must be between 1 and {time_steps}")

		valid_frames = (
			torch.arange(time_steps, device=frame_features.device).unsqueeze(0)
			< lengths.to(frame_features.device).unsqueeze(1)
		)
		frame_features = frame_features * valid_frames.unsqueeze(-1)
		frame_features = self.motion(frame_features)
		frame_features = frame_features * valid_frames.unsqueeze(-1)

		if torch.all(lengths == time_steps):
			sequence_output, _ = self.temporal(frame_features)
		else:
			packed = pack_padded_sequence(
				frame_features,
				lengths.cpu(),
				batch_first=True,
				enforce_sorted=False,
			)
			packed_output, _ = self.temporal(packed)
			sequence_output, _ = pad_packed_sequence(
				packed_output,
				batch_first=True,
				total_length=time_steps,
			)

		lengths_on_device = lengths.to(sequence_output.device)
		time_indices = torch.arange(time_steps, device=sequence_output.device).unsqueeze(0)
		valid_mask = time_indices < lengths_on_device.unsqueeze(1)
		normalized_positions = time_indices / (lengths_on_device.unsqueeze(1) - 1).clamp_min(1)

		logits = {}
		attention_weights = {}
		for index, category in enumerate(TOKEN_CATEGORIES):
			center = self.attention_centers[index]
			position_prior = -0.5 * ((normalized_positions - center) / self.attention_sigma) ** 2
			context, weights = self.attention[category](
				sequence_output,
				valid_mask,
				position_prior,
			)
			logits[category] = self.classifiers[category](self.dropout(context))
			attention_weights[category] = weights

		if return_attention:
			return logits, attention_weights
		return logits
