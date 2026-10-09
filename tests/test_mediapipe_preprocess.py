import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.append(str(SCRIPTS_DIR))

from mediapipe_preprocess import (  # noqa: E402
    LIP_LANDMARK_INDICES,
    crop_and_normalize,
    interpolate_missing_boxes,
    landmarks_to_mouth_box,
    resample_sequence,
    smooth_boxes,
)


class MediaPipePreprocessTests(unittest.TestCase):
    def test_lip_landmarks_create_a_square_in_bounds_box(self):
        landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(max(LIP_LANDMARK_INDICES) + 1)]
        for index, landmark_index in enumerate(LIP_LANDMARK_INDICES):
            landmarks[landmark_index] = SimpleNamespace(
                x=0.40 if index % 2 == 0 else 0.60,
                y=0.45 if index % 3 == 0 else 0.55,
            )

        box = landmarks_to_mouth_box(landmarks, (100, 200, 3), padding=0.25)

        self.assertEqual(box[2] - box[0], box[3] - box[1])
        self.assertGreaterEqual(box.min(), 0)
        self.assertLessEqual(box[2], 200)
        self.assertLessEqual(box[3], 100)

    def test_missing_boxes_are_interpolated_and_edges_are_filled(self):
        boxes = [None, np.array([0, 0, 10, 10]), None, np.array([10, 10, 20, 20]), None]
        result = interpolate_missing_boxes(boxes)

        np.testing.assert_allclose(result[0], [0, 0, 10, 10])
        np.testing.assert_allclose(result[2], [5, 5, 15, 15])
        np.testing.assert_allclose(result[4], [10, 10, 20, 20])

    def test_smoothing_reduces_a_single_box_jump(self):
        boxes = np.array(
            [
                [10, 10, 30, 30],
                [10, 10, 30, 30],
                [40, 40, 60, 60],
                [10, 10, 30, 30],
                [10, 10, 30, 30],
            ],
            dtype=np.float32,
        )
        smoothed = smooth_boxes(boxes, window_size=3)
        self.assertLess(smoothed[2, 0], boxes[2, 0])
        self.assertGreater(smoothed[2, 0], boxes[1, 0])

    def test_crop_and_temporal_resampling_have_model_ready_shapes(self):
        frame = np.full((80, 120, 3), 128, dtype=np.uint8)
        crop = crop_and_normalize(frame, [30, 10, 90, 70], output_size=(64, 64))
        sequence = np.stack([crop, crop * 0.5, crop * 0.25], axis=0)
        resampled = resample_sequence(sequence, 75)

        self.assertEqual(crop.shape, (64, 64))
        self.assertEqual(crop.dtype, np.float32)
        self.assertGreaterEqual(float(crop.min()), 0.0)
        self.assertLessEqual(float(crop.max()), 1.0)
        self.assertEqual(resampled.shape, (75, 64, 64))


if __name__ == "__main__":
    unittest.main()
