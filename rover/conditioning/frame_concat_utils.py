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

from dataclasses import dataclass
import torch
import torch.nn.functional as F
from einops import rearrange

@dataclass(frozen=True)
class FrameConcatStageConditioning:
    source_latents: torch.Tensor | None
    source_mask_latents: torch.Tensor | None
    source_coord_latents: torch.Tensor | None
    warped_latents: torch.Tensor | None
    warp_mask_latents: torch.Tensor | None
    warp_coord_latents: torch.Tensor | None
    stage: str
    drop_source: bool
    drop_warp: bool

def _build_segment_freqs(dit, t_start: int, f: int, h: int, w: int, device):
    """3D RoPE for one token segment occupying temporal positions [t_start, t_start + f)."""
    if t_start + f > dit.freqs[0].shape[0]:
        raise ValueError(f'Frame-concat segment needs temporal RoPE positions up to {t_start + f}, but only {dit.freqs[0].shape[0]} are precomputed. Lower --frame_concat_positional_embedding_offset or use fewer segments.')
    return torch.cat([dit.freqs[0][t_start:t_start + f].view(f, 1, 1, -1).expand(f, h, w, -1), dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1), dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)], dim=-1).reshape(f * h * w, 1, -1).to(device)

def build_frame_concat_freqs(dit, target_grid_size, num_segments: int, device, interleaved_tokens: bool=False):
    """RoPE for the frame-concat token sequence.

    Target, warp and source segments share ``target_grid_size`` and use a common
    temporal-offset schedule.
    """
    (f, h, w) = [int(v) for v in target_grid_size]
    if interleaved_tokens:
        freqs_base = torch.cat([dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1), dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1), dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)], dim=-1).reshape(f, h * w, 1, -1).to(device)
        return freqs_base.unsqueeze(1).expand(f, int(num_segments), h * w, 1, freqs_base.shape[-1]).reshape(f * int(num_segments) * h * w, 1, -1)
    offset = int(getattr(dit, 'frame_concat_positional_embedding_offset', 0) or 0)
    if offset <= 0:
        offset = max(31, f)
    if offset < f:
        raise ValueError(f'frame_concat_positional_embedding_offset must be >= latent frames ({f}), got {offset}')
    freqs = [_build_segment_freqs(dit, offset * i, f, h, w, device) for i in range(int(num_segments))]
    return torch.cat(freqs, dim=0)

def pack_frame_concat_mask(alpha_mask, target_f_latent: int, height: int, width: int, device, dtype):
    if alpha_mask is None:
        return None

    def normalize_mask(mask):
        if mask.shape[1] != 1 and mask.shape[2] == 1:
            mask = mask.permute(0, 2, 1, 3, 4)
        elif mask.shape[1] == 1:
            pass
        elif mask.shape[-1] == 1:
            mask = mask.permute(0, 4, 1, 2, 3)
        else:
            raise ValueError(f'Unsupported frame-concat mask shape: {tuple(mask.shape)}')
        return mask.to(device=device, dtype=dtype).clamp(0, 1)
    alpha = normalize_mask(alpha_mask)
    pixel_frames = 1 + 4 * (int(target_f_latent) - 1)
    alpha = F.interpolate(alpha, size=(pixel_frames, height, width), mode='trilinear', align_corners=False).clamp(0, 1)
    alpha = torch.cat([torch.repeat_interleave(alpha[:, :, 0:1], repeats=4, dim=2), alpha[:, :, 1:]], dim=2)
    return rearrange(alpha, 'b c (f sf) (h sh) (w sw) -> b (c sf sh sw) f h w', sf=4, sh=8, sw=8)

def pack_frame_concat_condition(condition, target_f_latent: int, height: int, width: int, device, dtype):
    if condition is None:
        return None
    if condition.shape[2] <= 8:
        cond = condition.permute(0, 2, 1, 3, 4)
    elif condition.shape[1] <= 8:
        cond = condition
    else:
        raise ValueError(f'Unsupported frame-concat condition shape: {tuple(condition.shape)}')
    cond = cond.to(device=device, dtype=dtype)
    pixel_frames = 1 + 4 * (int(target_f_latent) - 1)
    cond = F.interpolate(cond, size=(pixel_frames, height, width), mode='trilinear', align_corners=False)
    cond = torch.cat([torch.repeat_interleave(cond[:, :, 0:1], repeats=4, dim=2), cond[:, :, 1:]], dim=2)
    return rearrange(cond, 'b c (f sf) (h sh) (w sw) -> b (c sf sh sw) f h w', sf=4, sh=8, sw=8)

def sample_frame_concat_condition_dropout_mask(reference, dropout_prob: float, training: bool):
    if reference is None:
        return None
    dropout_prob = min(max(float(dropout_prob), 0.0), 1.0)
    if not training or dropout_prob <= 0.0:
        return torch.zeros(reference.shape[0], dtype=torch.bool, device=reference.device)
    if dropout_prob >= 1.0:
        return torch.ones(reference.shape[0], dtype=torch.bool, device=reference.device)
    return torch.rand(reference.shape[0], device=reference.device) < dropout_prob

def apply_frame_concat_condition_dropout(latents, mask_latents, dropout_prob: float, training: bool, drop_mask=None):
    """Replace selected condition samples with noise and zero their masks.

    ``drop_mask`` lets related condition branches share one per-sample dropout
    decision. When omitted, a mask is sampled from ``dropout_prob``.
    """
    dropout_prob = min(max(float(dropout_prob), 0.0), 1.0)
    if latents is None:
        return (latents, mask_latents, False)
    if drop_mask is None:
        drop_mask = sample_frame_concat_condition_dropout_mask(latents, dropout_prob, training)
    else:
        drop_mask = torch.as_tensor(drop_mask, dtype=torch.bool, device=latents.device).reshape(-1)
        if drop_mask.numel() == 1 and latents.shape[0] != 1:
            drop_mask = drop_mask.expand(latents.shape[0])
        elif drop_mask.numel() != latents.shape[0]:
            raise ValueError(f'drop_mask has {drop_mask.numel()} entries for batch size {latents.shape[0]}')
    if not bool(drop_mask.any()):
        return (latents, mask_latents, False)
    dropped_latents = latents.clone()
    dropped_latents[drop_mask] = torch.randn_like(dropped_latents[drop_mask])
    dropped_mask = mask_latents
    if mask_latents is not None:
        if mask_latents.shape[0] != latents.shape[0]:
            raise ValueError(f'mask_latents batch size {mask_latents.shape[0]} does not match latents {latents.shape[0]}')
        dropped_mask = mask_latents.clone()
        dropped_mask[drop_mask] = 0
    return (dropped_latents, dropped_mask, True)

def apply_frame_concat_stage_conditioning(*, source_latents, source_mask_latents, source_coord_latents, warped_latents, warp_mask_latents, warp_coord_latents, timestep, num_train_timesteps: int, enabled: bool, switch_timestep_ratio: float=0.85) -> FrameConcatStageConditioning:
    if not enabled:
        return FrameConcatStageConditioning(source_latents=source_latents, source_mask_latents=source_mask_latents, source_coord_latents=source_coord_latents, warped_latents=warped_latents, warp_mask_latents=warp_mask_latents, warp_coord_latents=warp_coord_latents, stage='none', drop_source=False, drop_warp=False)
    switch_timestep_ratio = min(max(float(switch_timestep_ratio), 0.0), 1.0)
    threshold = switch_timestep_ratio * float(num_train_timesteps)
    timestep_value = float(torch.as_tensor(timestep).detach().flatten()[0].to(dtype=torch.float32).item())
    if timestep_value > threshold:
        return FrameConcatStageConditioning(source_latents=None, source_mask_latents=None, source_coord_latents=None, warped_latents=warped_latents, warp_mask_latents=warp_mask_latents, warp_coord_latents=warp_coord_latents, stage='scaffold', drop_source=True, drop_warp=False)
    return FrameConcatStageConditioning(source_latents=source_latents, source_mask_latents=source_mask_latents, source_coord_latents=source_coord_latents, warped_latents=None, warp_mask_latents=None, warp_coord_latents=None, stage='source', drop_source=False, drop_warp=True)
