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

"""Camera-ray features for Rover's six-channel checkpoint contract."""
from collections.abc import Sequence

import torch


def prepare_camera_embedding(
    target_c2ws: Sequence[torch.Tensor],
    target_Ks: Sequence[torch.Tensor],
    image_height: int,
    image_width: int,
    patches_y: int,
    patches_x: int,
    device: torch.device | str,
    camera_sample_strategy: str = "first",
    drop_camera: bool = False,
) -> torch.Tensor:
    """Encode camera poses as moment/direction vectors on the patch grid.

    Poses have shape ``[B, 4, 4]`` and intrinsics ``[B, 4]`` in fx/fy/cx/cy
    order. The caller supplies poses relative to the first target camera.
    The result is ``[B, selected_frames, patches_y, patches_x, 6]`` with
    ``[origin cross direction, direction]`` channel order.

    The checkpoint's sampling convention places patch index i at
    ``(i + 1) * image_size / patch_count``. Keep this convention when supplying
    weights trained with these features; ordinary patch centers differ.
    """
    if not target_c2ws:
        raise ValueError("Camera embedding requires at least one target camera")
    if len(target_c2ws) != len(target_Ks):
        raise ValueError("Camera poses and intrinsics must have matching frame counts")
    if min(image_height, image_width, patches_y, patches_x) <= 0:
        raise ValueError("Image and patch-grid dimensions must be positive")

    if camera_sample_strategy == "first":
        selected_frames = [0, *range(1, len(target_c2ws), 4)]
    elif camera_sample_strategy == "last":
        selected_frames = list(range(0, len(target_c2ws), 4))
    else:
        raise ValueError(f"Unknown camera sampling strategy: {camera_sample_strategy}")

    execution_device = torch.device(device)
    with torch.autocast(device_type=execution_device.type, enabled=False):
        poses = torch.stack([pose.to(execution_device) for pose in target_c2ws], dim=1)
        calibration = torch.stack([K.to(execution_device) for K in target_Ks], dim=1)
        if poses.ndim != 4 or poses.shape[-2:] != (4, 4):
            raise ValueError("Camera poses must have shape [B, 4, 4] per frame")
        if calibration.ndim != 3 or calibration.shape[:2] != poses.shape[:2] or calibration.shape[-1] != 4:
            raise ValueError("Camera intrinsics must have shape [B, 4] per frame")
        output_dtype = poses.dtype
        poses = poses[:, selected_frames].to(torch.float32)
        calibration = calibration[:, selected_frames].to(torch.float32)

        # Build a two-coordinate image plane directly on the token grid.
        columns = torch.arange(patches_x, device=execution_device, dtype=torch.float32)
        rows = torch.arange(patches_y, device=execution_device, dtype=torch.float32)
        pixel_xy = torch.stack(torch.broadcast_tensors(columns[None, :], rows[:, None]), dim=-1)
        patch_extent = pixel_xy.new_tensor((image_width / patches_x, image_height / patches_y))
        # Keep the two half-patch operations for the checkpoint's float32 rounding.
        pixel_xy = (pixel_xy + 0.5) * patch_extent + patch_extent / 2
        focal = calibration[..., None, None, :2]
        principal = calibration[..., None, None, 2:]
        image_xy = (pixel_xy - principal) / focal
        homogeneous = torch.cat((image_xy, torch.ones_like(image_xy[..., :1])), dim=-1)
        unit_camera_rays = homogeneous / torch.linalg.vector_norm(homogeneous, dim=-1, keepdim=True)

        # Rotate spatial vectors without flattening or duplicating the pixel grid.
        world_rays = torch.einsum("bfyxj,bfij->bfyxi", unit_camera_rays, poses[..., :3, :3])
        origins = poses[..., :3, 3][..., None, None, :]
        moments = torch.linalg.cross(origins, world_rays, dim=-1)
        features = torch.cat((moments, world_rays), dim=-1)
        if drop_camera:
            features = torch.zeros_like(features)
    return features.to(output_dtype)
