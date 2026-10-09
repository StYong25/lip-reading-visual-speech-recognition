import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.append(str(SCRIPTS_DIR))

from trim_mediapipe_silence import (  # noqa: E402
    AlignmentBounds,
    alignment_to_frame_bounds,
    read_alignment_bounds,
    resample_sequence_linear,
    trim_tensor,
)


class TrimMediaPipeSilenceTests(unittest.TestCase):
    def test_alignment_parser_excludes_silence(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary_dir:
            align_path = Path(temporary_dir) / "sample.align"
            align_path.write_text(
                "0 20 sil\n20 30 bin\n30 40 blue\n40 50 at\n50 60 f\n60 70 two\n70 80 now\n80 100 sil\n",
                encoding="utf-8",
            )
            bounds = read_alignment_bounds(align_path)

        self.assertEqual(bounds.speech_start, 20)
        self.assertEqual(bounds.speech_end, 80)
        self.assertEqual(bounds.total_end, 100)
        self.assertEqual(bounds.words, ("bin", "blue", "at", "f", "two", "now"))

    def test_alignment_maps_to_tensor_frames_with_context(self):
        bounds = AlignmentBounds(20, 80, 100, ("word",))
        self.assertEqual(alignment_to_frame_bounds(bounds, 100, context_frames=3), (17, 83))

    def test_trim_and_resample_returns_fixed_model_shape(self):
        tensor = np.arange(100, dtype=np.float32).reshape(100, 1, 1, 1)
        bounds = AlignmentBounds(20, 80, 100, ("word",))
        trimmed, start, end = trim_tensor(
            tensor,
            bounds,
            context_frames=3,
            target_length=75,
            min_speech_frames=20,
        )

        self.assertEqual((start, end), (17, 83))
        self.assertEqual(trimmed.shape, (75, 1, 1, 1))
        self.assertAlmostEqual(float(trimmed[0, 0, 0, 0]), 17.0)
        self.assertAlmostEqual(float(trimmed[-1, 0, 0, 0]), 82.0)

    def test_linear_resampling_interpolates_between_frames(self):
        sequence = np.array([0.0, 10.0], dtype=np.float32).reshape(2, 1, 1, 1)
        result = resample_sequence_linear(sequence, 3)
        np.testing.assert_allclose(result[:, 0, 0, 0], [0.0, 5.0, 10.0])


if __name__ == "__main__":
    unittest.main()
