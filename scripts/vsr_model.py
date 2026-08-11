"""
Lightweight CPU-only VSR model for GRID sentence classification.

The network combines a depthwise-separable CNN encoder with a stacked LSTM
temporal head and a final classification layer over the closed GRID grammar.
"""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class GrammarConfig:
	command_size: int = 4
	color_size: int = 4
	preposition_size: int = 4
	letter_size: int = 25
	digit_size: int = 11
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
	def __init__(self, in_channels=1, feature_dim=128):
		super().__init__()
		self.net = nn.Sequential(
			nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1, bias=False),
			nn.BatchNorm2d(16),
			nn.ReLU(inplace=True),
			DepthwiseSeparableBlock(16, 32, stride=2),
			DepthwiseSeparableBlock(32, 64, stride=2),
			DepthwiseSeparableBlock(64, 96, stride=2),
			DepthwiseSeparableBlock(96, feature_dim, stride=1),
			nn.AdaptiveAvgPool2d((1, 1)),
		)

	def forward(self, x):
		features = self.net(x)
		return features.flatten(1)


class VSRNet(nn.Module):
	def __init__(self, feature_dim=128, lstm_hidden=256, lstm_layers=2, grammar=None):
		super().__init__()
		self.grammar = grammar or GrammarConfig()
		self.encoder = SpatialEncoder(in_channels=1, feature_dim=feature_dim)
		self.temporal = nn.LSTM(
			input_size=feature_dim,
			hidden_size=lstm_hidden,
			num_layers=lstm_layers,
			batch_first=True,
			bidirectional=False,
		)
		self.classifier = nn.Sequential(
			nn.Dropout(p=0.25),
			nn.Linear(lstm_hidden, self.grammar.class_count),
		)

	def forward(self, x):
		batch_size, time_steps, channels, height, width = x.shape
		x = x.reshape(batch_size * time_steps, channels, height, width)
		frame_features = self.encoder(x)
		frame_features = frame_features.reshape(batch_size, time_steps, -1)
		sequence_output, _ = self.temporal(frame_features)
		final_state = sequence_output[:, -1, :]
		return self.classifier(final_state)
