# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Portions adapted from NVIDIA GEN3C and Lyra 2.0 geometry utilities:
# https://github.com/nv-tlabs/GEN3C/blob/db2ffe12ced12ddafcec5e0422ee46ce8520746b/cosmos_predict1/diffusion/inference/forward_warp_utils_pytorch.py
# https://github.com/nv-tlabs/lyra/blob/9fffc9adc37004091ecf26ef03abfb3abdf4d59a/Lyra-2/lyra_2/_src/datasets/forward_warp_utils_pytorch.py
# Modified by NVIDIA for Rover: depth cleanup, numerical safeguards, and
# source/target coordinate conditioning.

from typing import Tuple, Optional
import torch.nn.functional as F
import os
import torch
import math
_RAY_TRIANGLE_INTERSECTION_FUNC = None
_RAY_TRIANGLE_INTERSECTION_IMPORT_FAILED = False

def inverse_with_conversion(mtx):
    inv_mtx = torch.linalg.inv(mtx.to(torch.float32))
    inv_mtx = torch.nan_to_num(inv_mtx, nan=0.0, posinf=0.0, neginf=0.0)
    return inv_mtx.to(mtx.dtype)

def create_grid(b: int, h: int, w: int, device='cpu', dtype=torch.float) -> torch.Tensor:
    """
    Create a dense grid of (x,y) coordinates of shape (b, 2, h, w).
    """
    x = torch.arange(0, w, device=device, dtype=dtype).view(1, 1, 1, w).expand(b, 1, h, w)
    y = torch.arange(0, h, device=device, dtype=dtype).view(1, 1, h, 1).expand(b, 1, h, w)
    return torch.cat([x, y], dim=1)

def get_max_exponent_for_dtype(dtype):
    if dtype == torch.bfloat16:
        return 80.0
    elif dtype == torch.float16:
        return 10.0
    elif dtype == torch.float32:
        return 80.0
    elif dtype == torch.float64:
        return 700.0
    else:
        return 80.0

def perturb_depth_along_rays(depth: torch.Tensor, strength: float=0.0) -> torch.Tensor:
    """Apply multiplicative low-frequency depth noise along camera rays.

    Changing depth scales each camera ray point without changing its pixel ray
    direction. This is intended for training-time warp-condition augmentation:
    use the returned tensor for reprojection only, and keep the original depth
    for source geometry.
    """
    strength = float(strength or 0.0)
    if depth is None or strength <= 0.0:
        return depth
    if depth.ndim < 2:
        return depth
    (h, w) = depth.shape[-2:]
    if h <= 0 or w <= 0:
        return depth
    calc_depth = depth.to(dtype=torch.float32)
    leading_shape = calc_depth.shape[:-2]
    leading_count = int(math.prod(leading_shape)) if leading_shape else 1
    low_h = max(1, h // 32)
    low_w = max(1, w // 32)
    local_noise = torch.randn(leading_count, 1, low_h, low_w, device=calc_depth.device, dtype=calc_depth.dtype)
    local_noise = F.interpolate(local_noise, size=(h, w), mode='bicubic', align_corners=False)
    local_noise = local_noise.reshape(*leading_shape, h, w)
    global_noise = torch.randn(*leading_shape, 1, 1, device=calc_depth.device, dtype=calc_depth.dtype)
    log_scale = local_noise * strength + global_noise * (0.4 * strength)
    log_scale = log_scale.clamp(min=-3.0 * strength, max=3.0 * strength)
    scale = torch.exp(log_scale)
    valid = torch.isfinite(calc_depth) & (calc_depth > 0.0)
    perturbed = torch.where(valid, calc_depth * scale, calc_depth)
    return perturbed.to(dtype=depth.dtype)

def reliable_depth_mask_range_batch(depth: torch.Tensor, window_size: int=5, ratio_thresh: float=0.05, eps: float=1e-06):
    """GEN3C-style local depth continuity mask used to identify occluding depth boundaries."""
    if depth.dim() == 3:
        depth_unsq = depth.unsqueeze(1)
    elif depth.dim() == 4:
        depth_unsq = depth
    else:
        raise ValueError('depth tensor must be of shape (B, H, W) or (B, 1, H, W)')
    local_max = F.max_pool2d(depth_unsq, kernel_size=window_size, stride=1, padding=window_size // 2)
    local_min = -F.max_pool2d(-depth_unsq, kernel_size=window_size, stride=1, padding=window_size // 2)
    local_mean = F.avg_pool2d(depth_unsq, kernel_size=window_size, stride=1, padding=window_size // 2)
    ratio = (local_max - local_min) / (local_mean + eps)
    return (ratio < ratio_thresh) & (depth_unsq > 0)

def apply_clean_points_mask(mask: Optional[torch.Tensor], depth: Optional[torch.Tensor], *, clean_points: bool=False, clean_points_continuity: bool=True, ratio_thresh: float=0.05) -> Optional[torch.Tensor]:
    """Filter source points before splatting, following Lyra2/GEN3C depth continuity cleanup."""
    if not clean_points or depth is None:
        return mask
    if mask is None:
        mask = torch.ones_like(depth)
    valid = (depth > 0).to(device=mask.device, dtype=mask.dtype)
    if clean_points_continuity:
        continuity = reliable_depth_mask_range_batch(depth, ratio_thresh=ratio_thresh).to(device=mask.device, dtype=mask.dtype)
        valid = valid * continuity
    return mask * valid

def project_points(world_points: torch.Tensor, w2c: torch.Tensor, intrinsic: torch.Tensor, return_cam_points: bool=False):
    """
    Projects 3D world points back into 2D pixel space.
    """
    world_points = world_points.unsqueeze(-1)
    (b, h, w, _, _) = world_points.shape
    ones_4d = torch.ones((b, h, w, 1, 1), device=world_points.device, dtype=world_points.dtype)
    world_points_homo = torch.cat([world_points, ones_4d], dim=3)
    trans_4d = w2c[:, None, None]
    camera_points_homo = torch.matmul(trans_4d, world_points_homo)
    camera_points = camera_points_homo[:, :, :, :3]
    intrinsic_4d = intrinsic[:, None, None]
    projected_points = torch.matmul(intrinsic_4d, camera_points)
    if return_cam_points:
        cam_points_3d = camera_points.squeeze(-1)
        return (projected_points, cam_points_3d)
    else:
        return projected_points

def bilinear_splatting(frame1: torch.Tensor, mask1: Optional[torch.Tensor], depth1: torch.Tensor, flow12: torch.Tensor, flow12_mask: Optional[torch.Tensor], is_image: bool=False, n_views=1, depth_weight_scale=50) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Bilinear splatting
    :param frame1: (b,c,h,w)
    :param mask1: (b,1,h,w): 1 for known, 0 for unknown. Optional
    :param depth1: (b,1,h,w)
    :param flow12: (b,2,h,w)
    :param flow12_mask: (b,1,h,w): 1 for valid flow, 0 for invalid flow. Optional
    :param is_image: if true, output will be clipped to (-1,1) range
    :return: warped_frame2: (b,c,h,w)
             mask2: (b,1,h,w): 1 for known and 0 for unknown
    """
    (b, c, h, w) = frame1.shape
    device = frame1.device
    dtype = frame1.dtype
    if mask1 is None:
        mask1 = torch.ones(size=(b, 1, h, w), device=device, dtype=dtype)
    if flow12_mask is None:
        flow12_mask = torch.ones(size=(b, 1, h, w), device=device, dtype=dtype)
    frame1 = torch.nan_to_num(frame1, nan=0.0, posinf=1.0 if is_image else 0.0, neginf=-1.0 if is_image else 0.0)
    mask1 = torch.nan_to_num(mask1, nan=0.0, posinf=0.0, neginf=0.0).clamp(0, 1)
    flow12_mask = torch.nan_to_num(flow12_mask, nan=0.0, posinf=0.0, neginf=0.0).clamp(0, 1)
    depth1 = torch.nan_to_num(depth1, nan=0.0, posinf=10000.0, neginf=0.0).clamp(min=0, max=10000.0)
    grid = create_grid(b, h, w, device=device, dtype=dtype).to(dtype)
    trans_pos = flow12 + grid
    safe_max = float(max(h, w) + 10)
    trans_pos = torch.nan_to_num(trans_pos, nan=-1.0, posinf=safe_max, neginf=-1.0)
    trans_pos = torch.clamp(trans_pos, min=-1.0, max=safe_max)
    trans_pos_offset = trans_pos + 1
    trans_pos_floor = torch.floor(trans_pos_offset).long()
    trans_pos_ceil = torch.ceil(trans_pos_offset).long()
    trans_pos_offset = torch.stack([torch.clamp(trans_pos_offset[:, 0], min=0, max=w + 1), torch.clamp(trans_pos_offset[:, 1], min=0, max=h + 1)], dim=1)
    trans_pos_floor = torch.stack([torch.clamp(trans_pos_floor[:, 0], min=0, max=w + 1), torch.clamp(trans_pos_floor[:, 1], min=0, max=h + 1)], dim=1)
    trans_pos_ceil = torch.stack([torch.clamp(trans_pos_ceil[:, 0], min=0, max=w + 1), torch.clamp(trans_pos_ceil[:, 1], min=0, max=h + 1)], dim=1)
    prox_weight_nw = (1 - (trans_pos_offset[:, 1:2] - trans_pos_floor[:, 1:2])) * (1 - (trans_pos_offset[:, 0:1] - trans_pos_floor[:, 0:1]))
    prox_weight_sw = (1 - (trans_pos_ceil[:, 1:2] - trans_pos_offset[:, 1:2])) * (1 - (trans_pos_offset[:, 0:1] - trans_pos_floor[:, 0:1]))
    prox_weight_ne = (1 - (trans_pos_offset[:, 1:2] - trans_pos_floor[:, 1:2])) * (1 - (trans_pos_ceil[:, 0:1] - trans_pos_offset[:, 0:1]))
    prox_weight_se = (1 - (trans_pos_ceil[:, 1:2] - trans_pos_offset[:, 1:2])) * (1 - (trans_pos_ceil[:, 0:1] - trans_pos_offset[:, 0:1]))
    clamped_depth1 = torch.clamp(depth1, min=0)
    log_depth1 = torch.log1p(clamped_depth1)
    exponent = log_depth1 / (log_depth1.max() + 1e-07) * depth_weight_scale
    max_exponent = get_max_exponent_for_dtype(depth1.dtype)
    clamped_exponent = torch.clamp(exponent, max=max_exponent)
    depth_weights = torch.exp(clamped_exponent) + 1e-07
    weight_nw = torch.moveaxis(prox_weight_nw * mask1 * flow12_mask / depth_weights, [0, 1, 2, 3], [0, 3, 1, 2])
    weight_sw = torch.moveaxis(prox_weight_sw * mask1 * flow12_mask / depth_weights, [0, 1, 2, 3], [0, 3, 1, 2])
    weight_ne = torch.moveaxis(prox_weight_ne * mask1 * flow12_mask / depth_weights, [0, 1, 2, 3], [0, 3, 1, 2])
    weight_se = torch.moveaxis(prox_weight_se * mask1 * flow12_mask / depth_weights, [0, 1, 2, 3], [0, 3, 1, 2])
    weight_nw = torch.nan_to_num(weight_nw, nan=0.0, posinf=0.0, neginf=0.0)
    weight_sw = torch.nan_to_num(weight_sw, nan=0.0, posinf=0.0, neginf=0.0)
    weight_ne = torch.nan_to_num(weight_ne, nan=0.0, posinf=0.0, neginf=0.0)
    weight_se = torch.nan_to_num(weight_se, nan=0.0, posinf=0.0, neginf=0.0)
    warped_frame = torch.zeros(size=(b, h + 2, w + 2, c), dtype=dtype, device=device)
    warped_weights = torch.zeros(size=(b, h + 2, w + 2, 1), dtype=dtype, device=device)
    frame1_cl = torch.moveaxis(frame1, [0, 1, 2, 3], [0, 3, 1, 2])
    batch_indices = torch.arange(b, device=device, dtype=torch.long)[:, None, None]
    warped_frame.index_put_((batch_indices, trans_pos_floor[:, 1], trans_pos_floor[:, 0]), frame1_cl * weight_nw, accumulate=True)
    warped_frame.index_put_((batch_indices, trans_pos_ceil[:, 1], trans_pos_floor[:, 0]), frame1_cl * weight_sw, accumulate=True)
    warped_frame.index_put_((batch_indices, trans_pos_floor[:, 1], trans_pos_ceil[:, 0]), frame1_cl * weight_ne, accumulate=True)
    warped_frame.index_put_((batch_indices, trans_pos_ceil[:, 1], trans_pos_ceil[:, 0]), frame1_cl * weight_se, accumulate=True)
    warped_weights.index_put_((batch_indices, trans_pos_floor[:, 1], trans_pos_floor[:, 0]), weight_nw, accumulate=True)
    warped_weights.index_put_((batch_indices, trans_pos_ceil[:, 1], trans_pos_floor[:, 0]), weight_sw, accumulate=True)
    warped_weights.index_put_((batch_indices, trans_pos_floor[:, 1], trans_pos_ceil[:, 0]), weight_ne, accumulate=True)
    warped_weights.index_put_((batch_indices, trans_pos_ceil[:, 1], trans_pos_ceil[:, 0]), weight_se, accumulate=True)
    if n_views > 1:
        warped_frame = warped_frame.reshape(b // n_views, n_views, h + 2, w + 2, c).sum(1)
        warped_weights = warped_weights.reshape(b // n_views, n_views, h + 2, w + 2, 1).sum(1)
    warped_frame_cf = torch.moveaxis(warped_frame, [0, 1, 2, 3], [0, 2, 3, 1])
    warped_weights_cf = torch.moveaxis(warped_weights, [0, 1, 2, 3], [0, 2, 3, 1])
    cropped_warped_frame = warped_frame_cf[:, :, 1:-1, 1:-1]
    cropped_weights = warped_weights_cf[:, :, 1:-1, 1:-1]
    cropped_warped_frame = torch.nan_to_num(cropped_warped_frame, nan=0.0, posinf=0.0, neginf=0.0)
    cropped_weights = torch.nan_to_num(cropped_weights, nan=0.0, posinf=0.0, neginf=0.0)
    mask = cropped_weights > 0
    zero_value = -1 if is_image else 0
    zero_tensor = torch.tensor(zero_value, dtype=frame1.dtype, device=frame1.device)
    safe_cropped_weights = torch.where(mask, cropped_weights.clamp_min(torch.finfo(cropped_weights.dtype).tiny), torch.ones_like(cropped_weights))
    warped_frame2 = torch.where(mask, cropped_warped_frame / safe_cropped_weights, zero_tensor)
    warped_frame2 = torch.nan_to_num(warped_frame2, nan=zero_value, posinf=zero_value, neginf=zero_value)
    mask2 = mask.to(frame1)
    if is_image:
        warped_frame2 = torch.clamp(warped_frame2, min=-1, max=1)
    return (warped_frame2, mask2)

def compute_transformed_points(depth1: torch.Tensor, transformation1: torch.Tensor, transformation2: torch.Tensor, intrinsic1: torch.Tensor, is_depth: bool=True, intrinsic2: Optional[torch.Tensor]=None, return_cam_points: bool=False):
    """
    Computes transformed position for each pixel location
    """
    (b, _, h, w) = depth1.shape
    if intrinsic2 is None:
        intrinsic2 = intrinsic1.clone()
    transformation = torch.bmm(transformation2, inverse_with_conversion(transformation1))
    device = depth1.device
    x1d = torch.arange(0, w, device=device, dtype=depth1.dtype)[None]
    y1d = torch.arange(0, h, device=device, dtype=depth1.dtype)[:, None]
    x2d = x1d.repeat([h, 1])
    y2d = y1d.repeat([1, w])
    ones_2d = torch.ones(size=(h, w), device=device, dtype=depth1.dtype)
    ones_4d = ones_2d[None, :, :, None, None].repeat([b, 1, 1, 1, 1])
    pos_vectors_homo = torch.stack([x2d, y2d, ones_2d], dim=2)[None, :, :, :, None]
    intrinsic1_inv = inverse_with_conversion(intrinsic1)
    intrinsic1_inv_4d = intrinsic1_inv[:, None, None]
    intrinsic2_4d = intrinsic2[:, None, None]
    depth_4d = depth1[:, 0][:, :, :, None, None]
    trans_4d = transformation[:, None, None]
    unnormalized_pos = torch.matmul(intrinsic1_inv_4d, pos_vectors_homo)
    if is_depth:
        world_points = depth_4d * unnormalized_pos
    else:
        direction_vectors = unnormalized_pos / torch.norm(unnormalized_pos, dim=-2, keepdim=True)
        world_points = depth_4d * direction_vectors
    world_points_homo = torch.cat([world_points, ones_4d], dim=3)
    trans_world_homo = torch.matmul(trans_4d, world_points_homo)
    trans_world = trans_world_homo[:, :, :, :3]
    trans_norm_points = torch.matmul(intrinsic2_4d, trans_world)
    if return_cam_points:
        cam_points = trans_world.squeeze(-1)
        return (trans_norm_points, cam_points)
    else:
        return trans_norm_points

def forward_warp(frame1: torch.Tensor, mask1: Optional[torch.Tensor], depth1: Optional[torch.Tensor], transformation1: Optional[torch.Tensor], transformation2: torch.Tensor, intrinsic1: Optional[torch.Tensor], intrinsic2: Optional[torch.Tensor], is_image=True, conditioned_normal1=None, cameraray_filtering=False, is_depth=True, render_depth=False, world_points1=None, foreground_masking=False, boundary_mask=None, clean_points: bool=False, clean_points_continuity: bool=True, clean_points_ratio_thresh: float=0.05) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Given a frame1 and global transformations transformation1 and transformation2, warps frame1 to next view using
    bilinear splatting.
    All arrays should be torch tensors with batch dimension and channel first
    :param frame1: (b, 3, h, w). If frame1 is not in the range [-1, 1], either set is_image=False when calling
                    bilinear_splatting on frame within this function, or modify clipping in bilinear_splatting()
                    method accordingly.
    :param mask1: (b, 1, h, w) - 1 for known, 0 for unknown. Optional
    :param depth1: (b, 1, h, w)
    :param transformation1: (b, 4, 4) extrinsic transformation matrix (camera-to-world pose) of first view. Required if depth1 is not None, or if cleaning is enabled.
    :param transformation2: (b, 4, 4) extrinsic transformation matrix (camera-to-world pose) of second view.
    :param intrinsic1: (b, 3, 3) camera intrinsic matrix. Required if depth1 is not None.
    :param intrinsic2: (b, 3, 3) camera intrinsic matrix. Optional (defaults to intrinsic1 if provided).
    :param is_image: bool, whether frame1 represents image data (affects clipping and fill value).
    :param conditioned_normal1: Optional (b, 3, h, w) normals for filtering.
    :param cameraray_filtering: bool, use camera rays for filtering instead of normals.
    :param is_depth: bool, whether depth1 represents depth along Z or distance to camera center. Used only if depth1 is not None.
    :param render_depth: bool, whether to also render and return the warped depth map.
    :param world_points1: Optional (b, h, w, 3) world points. Required if depth1 is None.
    :param foreground_masking: bool, enable foreground occlusion masking using mesh rendering.
    :param boundary_mask: Optional (b, h, w) mask for mesh generation, required if foreground_masking is True.
    :param clean_points: filter invalid and depth-discontinuous source points before splatting.
    """
    device = frame1.device
    (b, c, h, w) = frame1.shape
    dtype = frame1.dtype
    if mask1 is None:
        mask1 = torch.ones(size=(b, 1, h, w), device=device, dtype=frame1.dtype)
    if intrinsic2 is None:
        assert intrinsic1 is not None, 'intrinsic2 cannot be derived if intrinsic1 is None and intrinsic2 is None'
        intrinsic2 = intrinsic1.clone()
    if depth1 is None:
        assert world_points1.shape == (b, h, w, 3)
        trans_points1 = project_points(world_points1, transformation2, intrinsic2)
    else:
        assert mask1.shape == (b, 1, h, w)
        assert depth1.shape == (b, 1, h, w)
        assert transformation1.shape == (b, 4, 4)
        assert transformation2.shape == (b, 4, 4)
        assert intrinsic1.shape == (b, 3, 3)
        assert intrinsic2.shape == (b, 3, 3)
        depth1 = torch.nan_to_num(depth1, nan=10000.0)
        depth1 = torch.clamp(depth1, min=0, max=10000.0)
        mask1 = apply_clean_points_mask(mask1, depth1, clean_points=clean_points, clean_points_continuity=clean_points_continuity, ratio_thresh=clean_points_ratio_thresh)
        trans_points1 = compute_transformed_points(depth1, transformation1, transformation2, intrinsic1, is_depth, intrinsic2)
    mask1 = mask1 * (trans_points1[:, :, :, 2, 0].unsqueeze(1) > 0)
    trans_coordinates = trans_points1[:, :, :, :2, 0] / (trans_points1[:, :, :, 2:3, 0] + 1e-07)
    trans_coordinates = trans_coordinates.permute(0, 3, 1, 2)
    trans_depth1 = trans_points1[:, :, :, 2, 0].unsqueeze(1)
    grid = create_grid(b, h, w, device=device, dtype=dtype)
    flow12 = trans_coordinates - grid
    trans_depth1 = torch.nan_to_num(trans_depth1, nan=0.0, posinf=10000.0, neginf=0.0).clamp(min=0, max=10000.0)
    flow12 = torch.nan_to_num(flow12, nan=0.0, posinf=float(max(h, w) + 10), neginf=-float(max(h, w) + 10))
    (warped_frame2, mask2) = bilinear_splatting(frame1, mask1, trans_depth1, flow12, None, is_image=is_image)
    warped_depth2 = None
    if render_depth:
        warped_depth2 = bilinear_splatting(trans_depth1, mask1, trans_depth1, flow12, None, is_image=False)[0][:, 0]
    return (warped_frame2, mask2, warped_depth2, flow12)

def clean_warped_invalid_regions(warped_video: torch.Tensor, occ_mask: Optional[torch.Tensor], kernel_size: int=5) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if warped_video is None or occ_mask is None or int(kernel_size) <= 1:
        return (warped_video, occ_mask)
    kernel_size = int(kernel_size)
    if kernel_size % 2 == 0:
        kernel_size += 1
    (b, t) = warped_video.shape[:2]
    invalid = (occ_mask <= 0.5).to(dtype=warped_video.dtype).reshape(b * t, 1, *occ_mask.shape[-2:])
    invalid = F.max_pool2d(invalid, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    clean_mask = (1.0 - invalid).clamp(0, 1).reshape(b, t, 1, *occ_mask.shape[-2:]).to(device=warped_video.device, dtype=warped_video.dtype)
    return (warped_video * clean_mask, occ_mask * clean_mask.to(dtype=occ_mask.dtype))

def ensure_4x4(pose_tensor):
    """Helper to convert [B, N, 3, 4] to [B, N, 4, 4]"""
    if pose_tensor.shape[-2] == 3:
        (B, N, _, _) = pose_tensor.shape
        padding = torch.tensor([0, 0, 0, 1], device=pose_tensor.device, dtype=pose_tensor.dtype)
        padding = padding.view(1, 1, 1, 4).expand(B, N, 1, 4)
        pose_tensor = torch.cat([pose_tensor, padding], dim=-2)
    return pose_tensor

def extract_intrinsics(K_tensor):
    """Helper to convert [B, N, 3, 3] matrix to [B, N, 4] vector (fx, fy, cx, cy)"""
    fx = K_tensor[..., 0, 0]
    fy = K_tensor[..., 1, 1]
    cx = K_tensor[..., 0, 2]
    cy = K_tensor[..., 1, 2]
    return torch.stack([fx, fy, cx, cy], dim=-1)

def _encode_coordinate_depth(depth: torch.Tensor, depth_mode: str='minmax', valid_mask: Optional[torch.Tensor]=None):
    safe_depth = torch.nan_to_num(depth.to(dtype=torch.float32), nan=1.0, posinf=1.0, neginf=0.001)
    depth_mode = str(depth_mode).lower()
    if depth_mode == 'log':
        depth_enc = torch.log(safe_depth.clamp(min=0.001)).clamp(min=-5.0, max=5.0) / 5.0
    elif depth_mode == 'minmax':
        reduce_dims = tuple(range(1, safe_depth.ndim))
        if valid_mask is not None:
            valid = valid_mask.to(device=safe_depth.device, dtype=torch.bool)
            while valid.ndim < safe_depth.ndim:
                valid = valid.unsqueeze(2)
            valid = valid.expand_as(safe_depth)
            any_valid = valid.any(dim=reduce_dims, keepdim=True)
            depth_min = torch.where(valid, safe_depth, torch.full_like(safe_depth, float('inf'))).amin(dim=reduce_dims, keepdim=True)
            depth_max = torch.where(valid, safe_depth, torch.full_like(safe_depth, float('-inf'))).amax(dim=reduce_dims, keepdim=True)
            depth_min = torch.where(any_valid, depth_min, torch.zeros_like(depth_min))
            depth_max = torch.where(any_valid, depth_max, torch.ones_like(depth_max))
        else:
            depth_min = safe_depth.amin(dim=reduce_dims, keepdim=True)
            depth_max = safe_depth.amax(dim=reduce_dims, keepdim=True)
        depth_enc = 2.0 * (safe_depth - depth_min) / torch.clamp(depth_max - depth_min, min=1e-06) - 1.0
        depth_enc = depth_enc.clamp(min=-1.0, max=1.0)
    else:
        raise ValueError(f'Unknown coordinate depth mode: {depth_mode}')
    if valid_mask is not None:
        depth_enc = torch.where(valid_mask.to(device=depth_enc.device, dtype=torch.bool), depth_enc, torch.zeros_like(depth_enc))
    return depth_enc
_COORD_SHUFFLE_ENABLED = os.environ.get('FRAME_CONCAT_SHUFFLE_SOURCE_COORDS', '0') not in ('0', '', 'false', 'False')
_COORD_SHUFFLE_SEED = int(os.environ.get('FRAME_CONCAT_SHUFFLE_SEED', '1234'))
_COORD_SHUFFLE_PERM_CACHE: dict = {}

def _get_coord_permutation(H: int, W: int, device, seed: int) -> torch.Tensor:
    """Deterministic spatial permutation of H*W indices (cached per (H,W,seed))."""
    key = (int(H), int(W), int(seed))
    perm = _COORD_SHUFFLE_PERM_CACHE.get(key)
    if perm is None:
        gen = torch.Generator(device='cpu').manual_seed(int(seed))
        perm = torch.randperm(int(H) * int(W), generator=gen)
        _COORD_SHUFFLE_PERM_CACHE[key] = perm
    return perm.to(device)

def compute_source_coordinate_video(source_depth: torch.Tensor, H: int, W: int, device: torch.device, dtype: torch.dtype, depth_mode: str='minmax', shuffle_coords: Optional[bool]=None, shuffle_seed: Optional[int]=None):
    if source_depth.dim() == 4:
        source_depth = source_depth.unsqueeze(2)
    source_depth = source_depth.to(device=device, dtype=torch.float32)
    (B, N) = source_depth.shape[:2]
    (grid_y, grid_x) = torch.meshgrid(torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32), torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32), indexing='ij')
    uv = torch.stack([grid_x, grid_y], dim=0)
    do_shuffle = _COORD_SHUFFLE_ENABLED if shuffle_coords is None else bool(shuffle_coords)
    if do_shuffle:
        seed = _COORD_SHUFFLE_SEED if shuffle_seed is None else int(shuffle_seed)
        perm = _get_coord_permutation(H, W, device, seed)
        uv = uv.reshape(2, H * W)[:, perm].reshape(2, H, W)
    uv = uv.view(1, 1, 2, H, W).expand(B, N, -1, -1, -1)
    depth_enc = _encode_coordinate_depth(source_depth, depth_mode=depth_mode)
    return torch.cat([uv, depth_enc], dim=2).to(dtype=dtype)

def compute_warped_coordinate_video(data: dict, input_images: torch.Tensor, N_tgt: int, H: int, W: int, device: torch.device, dtype: torch.dtype, pairwise_correspondence: bool=False, depth_mode: str='minmax', depth_perturb_strength: float=0.0, clean_invalid_dilate: int=0, clean_points: bool=False, clean_points_continuity: bool=True, source_valid_mask: Optional[torch.Tensor]=None):
    (B, N_in) = input_images.shape[:2]

    def _dropout_outputs():
        coords = torch.zeros((B, N_tgt, 3, H, W), device=device, dtype=dtype)
        mask = torch.zeros((B, N_tgt, 1, H, W), device=device, dtype=dtype)
        return (coords, mask)
    compute_dtype = torch.float32
    input_w2c = ensure_4x4(data['pred_input_camera_poses']).to(device=device, dtype=compute_dtype)
    target_w2c = ensure_4x4(data['pred_target_camera_poses']).to(device=device, dtype=compute_dtype)
    input_intrinsic = data['pred_intri'].to(device=device, dtype=compute_dtype)
    target_intrinsic = data['pred_tgt_intri'].to(device=device, dtype=compute_dtype)
    input_depth = data['pred_depth'].to(device=device, dtype=compute_dtype)
    input_depth = perturb_depth_along_rays(input_depth, depth_perturb_strength)
    if input_intrinsic.dim() == 3:
        input_intrinsic = input_intrinsic.unsqueeze(1).expand(B, N_in, 3, 3)
    if target_intrinsic.dim() == 3:
        target_intrinsic = target_intrinsic.unsqueeze(1).expand(B, N_tgt, 3, 3)
    if input_depth.dim() == 4:
        input_depth = input_depth.unsqueeze(2)
    if source_valid_mask is not None:
        source_valid_mask = source_valid_mask.to(device=device, dtype=compute_dtype)
        if source_valid_mask.dim() == 4:
            source_valid_mask = source_valid_mask.unsqueeze(2)
        expected_shape = (B, N_in, 1, H, W)
        if tuple(source_valid_mask.shape) != expected_shape:
            raise ValueError(f'source_valid_mask must have shape {expected_shape}, got {tuple(source_valid_mask.shape)}')
        source_valid_mask = source_valid_mask.clamp(0, 1)
    coord_maps = compute_source_coordinate_video(source_depth=input_depth, H=H, W=W, device=device, dtype=compute_dtype, depth_mode=depth_mode)
    uv_maps = coord_maps[:, :, :2]
    if pairwise_correspondence:
        if N_in != N_tgt:
            raise ValueError(f'pairwise_correspondence requires N_in == N_tgt, got {N_in} and {N_tgt}')
        src_coord_flat = uv_maps.reshape(B * N_tgt, 2, H, W)
        src_depth_flat = input_depth.reshape(B * N_tgt, 1, H, W)
        src_w2c_flat = input_w2c.reshape(B * N_tgt, 4, 4)
        src_intri_flat = input_intrinsic.reshape(B * N_tgt, 3, 3)
        tgt_w2c_flat = target_w2c.reshape(B * N_tgt, 4, 4)
        tgt_intri_flat = target_intrinsic.reshape(B * N_tgt, 3, 3)
        src_valid_flat = source_valid_mask.reshape(B * N_tgt, 1, H, W) if source_valid_mask is not None else None
    else:
        src_coord_flat = uv_maps.unsqueeze(2).expand(B, N_in, N_tgt, 2, H, W).reshape(B * N_in * N_tgt, 2, H, W)
        src_depth_flat = input_depth.unsqueeze(2).expand(B, N_in, N_tgt, 1, H, W).reshape(B * N_in * N_tgt, 1, H, W)
        src_w2c_flat = input_w2c.unsqueeze(2).expand(B, N_in, N_tgt, 4, 4).reshape(B * N_in * N_tgt, 4, 4)
        src_intri_flat = input_intrinsic.unsqueeze(2).expand(B, N_in, N_tgt, 3, 3).reshape(B * N_in * N_tgt, 3, 3)
        tgt_w2c_flat = target_w2c.unsqueeze(1).expand(B, N_in, N_tgt, 4, 4).reshape(B * N_in * N_tgt, 4, 4)
        tgt_intri_flat = target_intrinsic.unsqueeze(1).expand(B, N_in, N_tgt, 3, 3).reshape(B * N_in * N_tgt, 3, 3)
        src_valid_flat = source_valid_mask.unsqueeze(2).expand(B, N_in, N_tgt, 1, H, W).reshape(B * N_in * N_tgt, 1, H, W) if source_valid_mask is not None else None
    use_clean_points = bool(clean_points)
    try:
        (warped_flat, mask_flat, warped_depth_flat, _) = forward_warp(frame1=src_coord_flat, mask1=src_valid_flat, depth1=src_depth_flat, transformation1=src_w2c_flat, transformation2=tgt_w2c_flat, intrinsic1=src_intri_flat, intrinsic2=tgt_intri_flat, is_image=True, is_depth=True, render_depth=True, clean_points=use_clean_points, clean_points_continuity=clean_points_continuity)
    except Exception as exc:
        print(f'[compute_warped_coordinate_video] WARNING: forward_warp failed; dropping coord condition. Error: {exc}')
        return _dropout_outputs()
    if pairwise_correspondence:
        coord_mask = mask_flat.reshape(B, N_tgt, 1, H, W).to(dtype=compute_dtype)
        warped_uv = warped_flat.reshape(B, N_tgt, 2, H, W)
        warped_depth = warped_depth_flat.reshape(B, N_tgt, 1, H, W)
        depth_enc = _encode_coordinate_depth(warped_depth, depth_mode=depth_mode, valid_mask=coord_mask)
        coord_video = torch.cat([warped_uv, depth_enc], dim=2)
        coord_video = torch.where(coord_mask > 0, coord_video, torch.zeros_like(coord_video))
        if int(clean_invalid_dilate or 0) > 1:
            (coord_video, coord_mask) = clean_warped_invalid_regions(coord_video, coord_mask, kernel_size=int(clean_invalid_dilate))
        return (coord_video.to(dtype=dtype), coord_mask.to(dtype=dtype))
    warped_uv = warped_flat.reshape(B, N_in, N_tgt, 2, H, W)
    mask = mask_flat.reshape(B, N_in, N_tgt, 1, H, W)
    warped_depth = warped_depth_flat.reshape(B, N_in, N_tgt, 1, H, W)
    depth_enc = _encode_coordinate_depth(warped_depth, depth_mode=depth_mode, valid_mask=mask)
    warped = torch.cat([warped_uv, depth_enc], dim=3)
    weights = mask + 1e-07
    coord_video = (warped * weights).sum(dim=1) / weights.sum(dim=1)
    coord_mask = (mask.sum(dim=1) > 0).to(dtype=compute_dtype)
    coord_video = torch.where(coord_mask > 0, coord_video, torch.zeros_like(coord_video))
    if int(clean_invalid_dilate or 0) > 1:
        (coord_video, coord_mask) = clean_warped_invalid_regions(coord_video, coord_mask, kernel_size=int(clean_invalid_dilate))
    return (coord_video.to(dtype=dtype), coord_mask.to(dtype=dtype))
