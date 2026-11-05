# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Small CPU contract tests; no weights or dataset downloads."""
import unittest
import numpy as np
import torch
from rover.inputs import pad_inputs, validate_inputs, prepare_conditioning


class InputContractTest(unittest.TestCase):
    def data(self):
        K = np.array([[32., 0., 16.], [0., 32., 16.], [0., 0., 1.]], np.float32)
        return dict(rgb=np.zeros((49, 32, 32, 3), np.uint8), depth=np.ones((49, 32, 32), np.float32),
                    source_w2c=np.repeat(np.eye(4, dtype=np.float32)[None], 49, axis=0),
                    target_c2w=np.repeat(np.eye(4, dtype=np.float32)[None], 49, axis=0),
                    source_K=np.repeat(K[None], 49, axis=0), target_K=np.repeat(K[None], 49, axis=0))

    def test_mismatched_frame_counts(self):
        data = self.data()
        data["rgb"] = data["rgb"][:48]
        with self.assertRaises(ValueError):
            validate_inputs(data)

    def test_empty_or_long_input(self):
        for n in (0, 50):
            with self.subTest(frames=n):
                data = {key: np.repeat(value[:1], n, axis=0) for key, value in self.data().items()}
                with self.assertRaises(ValueError):
                    pad_inputs(data)

    def test_short_inputs_repeat_last_aligned_frame(self):
        original = self.data()
        original["rgb"][:] = np.arange(49, dtype=np.uint8)[:, None, None, None]
        original["depth"][:] = 1 + np.arange(49, dtype=np.float32)[:, None, None]
        original["source_w2c"][:, 0, 3] = np.arange(49) * 0.01
        original["target_c2w"][:, 1, 3] = np.arange(49) * 0.02
        original["source_K"][:, 0, 0] += np.arange(49)
        original["target_K"][:, 1, 1] += np.arange(49)
        for n in (1, 17, 48):
            with self.subTest(frames=n):
                data = {key: value[:n].copy() for key, value in original.items()}
                padded = pad_inputs(data)
                indices = np.minimum(np.arange(49), n - 1)
                for key, value in data.items():
                    np.testing.assert_array_equal(padded[key], value[indices])
                    np.testing.assert_array_equal(value, original[key][:n])
                    self.assertEqual(padded[key].dtype, value.dtype)

    def test_full_length_input_unchanged(self):
        data = self.data()
        self.assertIs(pad_inputs(data), data)

    def test_short_conditioning_matches_explicit_padding(self):
        short = {key: value[:17] for key, value in self.data().items()}
        short["rgb"][:] = np.arange(17, dtype=np.uint8)[:, None, None, None]
        indices = np.minimum(np.arange(49), 16)
        explicit = {key: value[indices] for key, value in short.items()}
        actual = prepare_conditioning(short, device="cpu")
        expected = prepare_conditioning(explicit, device="cpu")
        for key in ("context_frames", "input_depths", "warped_video", "source_coord_video",
                    "warp_coord_video", "rgb_occ_mask", "occ_mask"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        for key in ("input_c2ws", "target_c2ws", "input_Ks", "target_Ks"):
            self.assertEqual(len(actual[key]), 49)
            for a, b in zip(actual[key], expected[key]):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_no_invalid_camera(self):
        data = self.data()
        data["target_c2w"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_inputs(data)

    def test_negative_depth(self):
        data = self.data()
        data["depth"][0, 0, 0] = -1
        with self.assertRaises(ValueError):
            validate_inputs(data)

    def test_frame_without_valid_depth(self):
        data = self.data()
        data["depth"][0] = 0
        with self.assertRaises(ValueError):
            validate_inputs(data)

    def test_missing_depth_is_masked(self):
        data = self.data()
        data["rgb"][:] = 128
        data["depth"][:, 12:20, 12:20] = 0
        original_depth = data["depth"].copy()
        conditions = prepare_conditioning(data, device="cpu")
        np.testing.assert_array_equal(data["depth"], original_depth)
        for key in ("warped_video", "source_coord_video", "warp_coord_video"):
            self.assertTrue(conditions[key].isfinite().all().item())
        for key in ("rgb_occ_mask", "occ_mask"):
            self.assertTrue((conditions[key][..., 14:18, 14:18] == 0).all().item())
            self.assertTrue((conditions[key][..., 4:8, 4:8] > 0).all().item())

    def test_cpu_preparation(self):
        conditions = prepare_conditioning(self.data(), device="cpu")
        self.assertEqual(conditions["warped_video"].shape, (1, 49, 3, 32, 32))
        self.assertEqual(len(conditions["target_c2ws"]), 49)


if __name__ == "__main__":
    unittest.main()
