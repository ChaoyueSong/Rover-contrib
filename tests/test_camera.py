# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Analytic contracts for the six-channel camera tokens used by Rover.

Expected values come from scalar ray geometry.
"""
import math
import unittest

import torch

from rover.conditioning.camera import prepare_camera_embedding


class CameraContractTest(unittest.TestCase):
    @staticmethod
    def cameras(count=3, batch=2, dtype=torch.float32):
        poses, intrinsics = [], []
        for frame in range(count):
            pose = torch.eye(4).repeat(batch, 1, 1)
            for index in range(batch):
                pose[index, :3, 3] = torch.tensor([frame + 1.25, index - 2.5, 0.75])
                if index % 2:
                    pose[index, :3, :3] = torch.tensor([
                        [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0],
                    ])
                else:
                    pose[index, :3, :3] = torch.tensor([
                        [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0],
                    ])
            calibration = torch.tensor([[11.0 + frame, 9.0, 5.0, 4.0]]).repeat(batch, 1)
            poses.append(pose.to(dtype))
            intrinsics.append(calibration.to(dtype))
        return poses, intrinsics

    @staticmethod
    def scalar_ray(pose, calibration, x, y):
        """Return [origin cross direction, direction] by scalar arithmetic."""
        fx, fy, cx, cy = [float(value) for value in calibration]
        local = [(x - cx) / fx, (y - cy) / fy, 1.0]
        norm = math.sqrt(sum(value * value for value in local))
        local = [value / norm for value in local]
        direction = [sum(float(pose[row, col]) * local[col] for col in range(3))
                     for row in range(3)]
        ox, oy, oz = [float(pose[index, 3]) for index in range(3)]
        dx, dy, dz = direction
        return [oy * dz - oz * dy, oz * dx - ox * dz, ox * dy - oy * dx,
                dx, dy, dz]

    def test_six_channels_use_patch_coordinates_and_world_pose(self):
        poses, intrinsics = self.cameras(count=3, batch=2)
        embedding = prepare_camera_embedding(
            poses, intrinsics, image_height=18, image_width=30,
            patches_y=3, patches_x=5, device="cpu",
        )
        self.assertEqual(embedding.shape, (2, 2, 3, 5, 6))
        for batch in range(2):
            for selected, frame in enumerate((0, 1)):
                for row in range(3):
                    for column in range(5):
                        # Sample each token at (index + 1) * patch, including
                        # the final pixel-space edge.
                        expected = self.scalar_ray(
                            poses[frame][batch], intrinsics[frame][batch],
                            x=(column + 1) * 6.0, y=(row + 1) * 6.0,
                        )
                        torch.testing.assert_close(
                            embedding[batch, selected, row, column],
                            torch.tensor(expected), rtol=2e-6, atol=5e-7,
                        )
        directions, moments = embedding[..., 3:], embedding[..., :3]
        torch.testing.assert_close(directions.norm(dim=-1), torch.ones_like(directions[..., 0]))
        torch.testing.assert_close((directions * moments).sum(dim=-1),
                                   torch.zeros_like(directions[..., 0]), atol=5e-7, rtol=0)

    def test_frame_sampling_keeps_pose_and_intrinsics_aligned(self):
        for count in (1, 2, 4, 5, 6, 9, 11, 49):
            poses, intrinsics = self.cameras(count=count, batch=3)
            for strategy in ("first", "last"):
                with self.subTest(frames=count, strategy=strategy):
                    selected = ([0] + list(range(1, count, 4)) if strategy == "first"
                                else list(range(0, count, 4)))
                    embedding = prepare_camera_embedding(
                        poses, intrinsics, image_height=16, image_width=32,
                        patches_y=2, patches_x=4, device=torch.device("cpu"),
                        camera_sample_strategy=strategy,
                    )
                    self.assertEqual(embedding.shape, (3, len(selected), 2, 4, 6))
                    for output_frame, input_frame in enumerate(selected):
                        for batch in range(3):
                            expected = self.scalar_ray(
                                poses[input_frame][batch], intrinsics[input_frame][batch],
                                x=8.0, y=8.0,
                            )
                            torch.testing.assert_close(
                                embedding[batch, output_frame, 0, 0], torch.tensor(expected),
                                rtol=2e-6, atol=5e-6,
                            )

    def test_fractional_non_square_token_grid(self):
        poses, intrinsics = self.cameras(count=1, batch=1)
        embedding = prepare_camera_embedding(
            poses, intrinsics, image_height=19, image_width=31,
            patches_y=3, patches_x=5, device="cpu",
        )
        self.assertEqual(embedding.shape, (1, 1, 3, 5, 6))
        for row, column in ((0, 0), (1, 2), (2, 4)):
            expected = self.scalar_ray(poses[0][0], intrinsics[0][0],
                                       x=(column + 1) * 31.0 / 5,
                                       y=(row + 1) * 19.0 / 3)
            torch.testing.assert_close(embedding[0, 0, row, column], torch.tensor(expected),
                                       rtol=2e-6, atol=5e-7)

    def test_pose_dtype_is_restored_and_autocast_cannot_change_geometry(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                poses, intrinsics = self.cameras(count=6, batch=2, dtype=dtype)
                kwargs = dict(target_c2ws=poses, target_Ks=intrinsics,
                              image_height=32, image_width=48, patches_y=2, patches_x=3)
                expected = prepare_camera_embedding(**kwargs, device="cpu")
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    actual = prepare_camera_embedding(**kwargs, device=torch.device("cpu"))
                self.assertEqual(actual.dtype, dtype)
                self.assertEqual(actual.device.type, "cpu")
                self.assertTrue(actual.isfinite().all().item())
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_drop_camera_zeroes_all_channels_without_changing_shape_or_dtype(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                poses, intrinsics = self.cameras(count=11, batch=2, dtype=dtype)
                kwargs = dict(target_c2ws=poses, target_Ks=intrinsics,
                              image_height=18, image_width=30, patches_y=3,
                              patches_x=5, device="cpu", camera_sample_strategy="last")
                embedding = prepare_camera_embedding(**kwargs)
                dropped = prepare_camera_embedding(**kwargs, drop_camera=True)
                self.assertGreater(embedding.abs().max().item(), 0)
                self.assertEqual(dropped.shape, (2, 3, 3, 5, 6))
                self.assertEqual(dropped.dtype, dtype)
                torch.testing.assert_close(dropped, torch.zeros_like(embedding), rtol=0, atol=0)

    def test_inputs_are_preserved_and_empty_sequence_is_rejected(self):
        poses, intrinsics = self.cameras(count=3, batch=2)
        original_poses = [pose.clone() for pose in poses]
        original_intrinsics = [calibration.clone() for calibration in intrinsics]
        prepare_camera_embedding(poses, intrinsics, 18, 30, 3, 5, "cpu")
        for actual, expected in zip(poses + intrinsics, original_poses + original_intrinsics):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            prepare_camera_embedding([], [], 18, 30, 3, 5, "cpu")


if __name__ == "__main__":
    unittest.main()
