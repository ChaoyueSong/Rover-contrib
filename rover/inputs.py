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

"""RGB/depth/camera inputs, padding to 49 frames, and training-aligned reprojection."""
import io
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .geometry import (compute_source_coordinate_video, compute_warped_coordinate_video,
                       ensure_4x4, extract_intrinsics, forward_warp)


def read_tar_inputs(tar_path, depth_path, target_camera_path, height=480, width=832):
    """Read 1–49 source frames from images/ in a TAR and their depth/camera NPZs."""
    with tarfile.open(tar_path) as archive:
        members = [m for m in archive.getmembers() if m.isfile() and "images/" in m.name
                   and "_bg_removed" not in m.name and Path(m.name).suffix.lower() in {".png", ".jpg", ".jpeg"}]
        members.sort(key=lambda m: int(Path(m.name).stem))
        if not 1 <= len(members) <= 49:
            raise ValueError(f"Expected 1–49 frames in the tar, found {len(members)}")
        rgb = np.stack([np.asarray(Image.open(io.BytesIO(archive.extractfile(m).read())).convert("RGB").resize(
            (width, height), Image.Resampling.LANCZOS)) for m in members])
    with np.load(depth_path, allow_pickle=False) as geometry:
        depth = geometry["depth"]
        K = geometry["intrinsics"].copy()
        w2c = geometry["extrinsics"].astype(np.float32)
        if len(depth) != len(rgb) or len(w2c) != len(rgb):
            raise ValueError("RGB, depth and source cameras must have the same frame count")
        old_h, old_w = depth.shape[-2:]
        depth = torch.stack([F.interpolate(torch.from_numpy(d).float()[None, None],
            size=(height, width), mode="bilinear", align_corners=False)[0, 0] for d in depth]).numpy()
        if K.ndim == 2:
            K = np.repeat(K[None], len(rgb), axis=0)
        normalized = np.all((K[:, 0, 2] < 1) & (K[:, 0, 2] > 0))
        sx, sy = (width, height) if normalized else (width / old_w, height / old_h)
        # Preserve the array dtype while scaling the intrinsics.
        K[:, 0, 0] *= sx
        K[:, 1, 1] *= sy
        K[:, 0, 2] *= sx
        K[:, 1, 2] *= sy
    with np.load(target_camera_path, allow_pickle=False) as camera:
        key = "cam_c2w" if "cam_c2w" in camera else "c2ws"
        target_c2w = np.asarray(camera[key], dtype=np.float32)
    # Both views use the source intrinsics scaled to the inference resolution.
    return validate_inputs(dict(rgb=rgb, depth=depth, source_w2c=w2c,
                                source_K=K, target_c2w=target_c2w, target_K=K.copy()))


def validate_inputs(data):
    rgb = data["rgb"]
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or not 1 <= rgb.shape[0] <= 49 or rgb.shape[-1] != 3:
        raise ValueError("rgb must be uint8 [N,H,W,3] with 1–49 frames, in RGB order")
    n, h, w, _ = rgb.shape
    if h % 16 or w % 16:
        raise ValueError("Height and width must be divisible by 16; resize RGB/depth/K together")
    shapes = {"depth": (n, h, w), "source_K": (n, 3, 3),
              "target_K": (n, 3, 3), "target_c2w": (n, 4, 4)}
    for name, shape in shapes.items():
        if data[name].shape != shape or not np.isfinite(data[name]).all():
            raise ValueError(f"{name} must be finite with shape {shape}")
    if data["source_w2c"].shape not in {(n, 3, 4), (n, 4, 4)} or not np.isfinite(data["source_w2c"]).all():
        raise ValueError(f"source_w2c must be finite [{n},3,4] or [{n},4,4]")
    if (data["depth"] < 0).any() or not (data["depth"] > 0).any(axis=(1, 2)).all():
        raise ValueError("Depth must be non-negative camera-Z depth with valid pixels in every frame; zero marks missing depth")
    return data


def pad_inputs(data):
    """Repeat the last aligned RGB/depth/camera entry until there are 49 frames."""
    validate_inputs(data)
    count = len(data["rgb"])
    if count == 49:
        return data
    padded = dict(data)
    for key in ("rgb", "depth", "source_w2c", "source_K", "target_c2w", "target_K"):
        value = data[key]
        padded[key] = np.concatenate([value, np.repeat(value[-1:], 49 - count, axis=0)], axis=0)
    return padded


@torch.no_grad()
def prepare_conditioning(data, device="cuda", dtype=torch.bfloat16):
    """Numerical order, quantization and splatting follow the original rover entrypoint."""
    data = pad_inputs(data)
    h, w = data["rgb"].shape[1:3]
    rgb01 = (torch.from_numpy(data["rgb"]).permute(0, 3, 1, 2).float() / 255.0)[None].to(device=device, dtype=dtype)
    context = rgb01 * 2.0 - 1.0
    depth = torch.from_numpy(data["depth"]).float()[None].to(device)
    w2c = ensure_4x4(torch.from_numpy(data["source_w2c"]).float()[None].to(device))
    source_c2w = torch.linalg.inv(w2c)
    K = torch.from_numpy(data["source_K"]).float()[None].to(device)
    target_c2w = torch.from_numpy(data["target_c2w"]).float().to(device)
    target_w2c = torch.stack([torch.linalg.inv(c) for c in target_c2w])[None]
    target_K = torch.from_numpy(data["target_K"]).float()[None].to(device)
    geometry = dict(pred_input_camera_poses=w2c, pred_target_camera_poses=target_w2c,
                    pred_intri=K, pred_tgt_intri=target_K, pred_depth=depth)
    warp_coords, coord_mask = compute_warped_coordinate_video(
        data=geometry, input_images=rgb01, N_tgt=49, H=h, W=w, device=device, dtype=dtype,
        pairwise_correspondence=True, depth_mode="minmax", clean_points=True, clean_invalid_dilate=0)
    warp, validity, _, _ = forward_warp(
        frame1=(rgb01 * 2.0 - 1.0).float().reshape(49, 3, h, w), mask1=None,
        depth1=depth.reshape(49, 1, h, w), transformation1=w2c.reshape(49, 4, 4),
        transformation2=target_w2c.reshape(49, 4, 4), intrinsic1=K.reshape(49, 3, 3),
        intrinsic2=target_K.reshape(49, 3, 3), is_image=True, is_depth=True,
        render_depth=False, clean_points=True)
    # The intermediate cast to bf16 is intentional and matches the old evaluator.
    warp01 = ((warp.reshape(1, 49, 3, h, w) + 1) / 2).clamp(0, 1).to(dtype)
    warp = warp01 * 2.0 - 1.0
    source_coords = compute_source_coordinate_video(depth, h, w, device, dtype, depth_mode="minmax")
    return dict(context_frames=context, extra_reference_images=context[:, :1],
                input_depths=depth, input_c2ws=[source_c2w[:, i] for i in range(49)],
                target_c2ws=[target_c2w[i:i+1] for i in range(49)],
                input_Ks=[extract_intrinsics(K[:, i:i+1])[:, 0] for i in range(49)],
                target_Ks=[extract_intrinsics(target_K[:, i:i+1])[:, 0] for i in range(49)],
                source_mask=torch.ones(1, 49, 1, h, w, device=device, dtype=dtype),
                source_coord_video=source_coords, warped_video=warp,
                warp_coord_video=warp_coords, occ_mask=coord_mask,
                rgb_occ_mask=validity.reshape(1, 49, 1, h, w).to(dtype), height=h, width=w)
