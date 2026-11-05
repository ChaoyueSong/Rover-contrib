# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lossless output contracts without weights, CUDA, or video codecs."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from rover.output import write_png_sequence


class OutputContractTest(unittest.TestCase):
    def frames(self):
        return np.arange(49 * 8 * 12 * 3, dtype=np.uint8).reshape(49, 8, 12, 3)

    def test_exact_rgb_roundtrip_and_sequence_metadata(self):
        frames = self.frames()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gen"
            metadata = write_png_sequence(path, frames, fps=8)
            files = sorted(path.iterdir())
            self.assertEqual([p.name for p in files], [f"{i:04d}.png" for i in range(49)])
            self.assertEqual(metadata, {
                "format": "PNG", "frames": 49, "fps": 8, "size": [12, 8],
                "directory": "gen", "pattern": "%04d.png",
            })
            for index, file in enumerate(files):
                with Image.open(file) as image:
                    self.assertEqual(image.format, "PNG")
                    np.testing.assert_array_equal(np.asarray(image), frames[index])

    def test_existing_frames_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            original = path / "keep.txt"
            original.write_text("preserve")
            with self.assertRaises(FileExistsError):
                write_png_sequence(path, self.frames(), fps=8)
            self.assertEqual(original.read_text(), "preserve")
            self.assertEqual(list(path.iterdir()), [original])

    def test_invalid_data_does_not_create_output(self):
        cases = [self.frames()[:48], self.frames().astype(np.float32),
                 self.frames()[..., :1], self.frames()[:, :0]]
        with tempfile.TemporaryDirectory() as directory:
            for index, frames in enumerate(cases):
                with self.subTest(case=index):
                    path = Path(directory) / str(index)
                    with self.assertRaises(ValueError):
                        write_png_sequence(path, frames, fps=8)
                    self.assertFalse(path.exists())

    def test_invalid_fps_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gen"
            with self.assertRaises(ValueError):
                write_png_sequence(path, self.frames(), fps=0)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
