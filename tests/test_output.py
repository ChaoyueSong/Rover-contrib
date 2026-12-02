# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MP4 output contracts without weights or CUDA (uses the imageio-ffmpeg binary)."""

from pathlib import Path
import tempfile
import unittest

import imageio.v2 as imageio
import numpy as np

from rover.output import write_mp4


class OutputContractTest(unittest.TestCase):
    def frames(self, height=16, width=24):
        # Flat per-frame colors keep H.264 error small enough for a tight tolerance.
        levels = np.linspace(16, 235, 49).astype(np.uint8)
        return np.broadcast_to(levels[:, None, None, None], (49, height, width, 3)).copy()

    def test_roundtrip_and_video_metadata(self):
        frames = self.frames()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gen.mp4"
            metadata = write_mp4(path, frames, fps=8)
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ["gen.mp4"])
            self.assertEqual(metadata, {
                "format": "MP4", "codec": "h264", "crf": 18, "pix_fmt": "yuv420p",
                "frames": 49, "fps": 8, "size": [24, 16], "file": "gen.mp4",
            })
            with imageio.get_reader(path) as reader:
                decoded = np.stack([np.asarray(frame) for frame in reader])
            self.assertEqual(decoded.shape, frames.shape)
            self.assertLess(np.abs(decoded.astype(np.int16) - frames).mean(), 3.0)

    def test_existing_video_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gen.mp4"
            path.write_bytes(b"preserve")
            with self.assertRaises(FileExistsError):
                write_mp4(path, self.frames(), fps=8)
            self.assertEqual(path.read_bytes(), b"preserve")

    def test_invalid_data_does_not_create_output(self):
        cases = [self.frames()[:48], self.frames().astype(np.float32),
                 self.frames()[..., :1], self.frames()[:, :0], self.frames(height=15)]
        with tempfile.TemporaryDirectory() as directory:
            for index, frames in enumerate(cases):
                with self.subTest(case=index):
                    path = Path(directory) / f"{index}.mp4"
                    with self.assertRaises(ValueError):
                        write_mp4(path, frames, fps=8)
                    self.assertEqual(list(Path(directory).iterdir()), [])

    def test_invalid_fps_or_suffix_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, fps in (("gen.mp4", 0), ("gen.avi", 8)):
                with self.subTest(name=name, fps=fps):
                    with self.assertRaises(ValueError):
                        write_mp4(Path(directory) / name, self.frames(), fps=fps)
                    self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
