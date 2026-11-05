# SPDX-License-Identifier: Apache-2.0
# Copyright [2023] [Zhongjie Duan]
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Portions adapted from DiffSynth-Studio and Wan2.1 (Apache-2.0).
#
# Modified by NVIDIA for Rover: add camera and source-frame conditioning, warped-frame guidance, and packed attention paths.
#
# Apache-2.0 applies to the portions identified above.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Attribution and full licenses: see THIRD_PARTY_NOTICES.md and LICENSES/.

import math
from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from .utils import hash_state_dict_keys

def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False):
    q = rearrange(q, 'b s (n d) -> b n s d', n=num_heads)
    k = rearrange(k, 'b s (n d) -> b n s d', n=num_heads)
    v = rearrange(v, 'b s (n d) -> b n s d', n=num_heads)
    x = F.scaled_dot_product_attention(q, k, v)
    x = rearrange(x, 'b n s d -> b s (n d)', n=num_heads)
    return x

def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift

def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(10000, -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(dim // 2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)

def precompute_freqs_cis_3d(dim: int, end: int=1024, theta: float=10000.0):
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return (f_freqs_cis, h_freqs_cis, w_freqs_cis)

def precompute_freqs_cis(dim: int, end: int=1024, theta: float=10000.0):
    freqs = 1.0 / theta ** (torch.arange(0, dim, 2)[:dim // 2].double() / dim)
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis

def rope_apply(x, freqs, num_heads):
    x = rearrange(x, 'b s (n d) -> b s n d', n=num_heads)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)

class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-05):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        return self.norm(x.float()).to(dtype) * self.weight

class AttentionModule(nn.Module):

    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v):
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
        return x

class SelfAttention(nn.Module):

    def __init__(self, dim: int, num_heads: int, eps: float=1e-06):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x, freqs, qk_bias=None):
        x_qk = x if qk_bias is None else x + qk_bias
        q = self.norm_q(self.q(x_qk))
        k = self.norm_k(self.k(x_qk))
        v = self.v(x)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        x = self.attn(q, k, v)
        return self.o(x)

class CrossAttention(nn.Module):

    def __init__(self, dim: int, num_heads: int, eps: float=1e-06, has_image_input: bool=False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        x = self.attn(q, k, v)
        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)

class GateModule(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual

class DiTBlock(nn.Module):

    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float=1e-06):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim ** 0.5)
        self.gate = GateModule()
        self.cam_encoder = None
        self.projector = None
        self.camera_qk_injection = False
        self.cam_encoder_hr = None
        self.coord_encoder = None
        self.coord_qk_sincos_multires = 0

    @staticmethod
    def _coord_sincos_embed(x: torch.Tensor, multires: int) -> torch.Tensor:
        """Channel-last sinusoidal expansion (mirrors WanModel._coord_sincos_embed)."""
        if multires <= 0:
            return x
        x_float = x.float()
        embeds = []
        for i in range(int(multires)):
            freq = 2.0 ** i * math.pi
            embeds.append(torch.sin(x_float * freq))
            embeds.append(torch.cos(x_float * freq))
        return torch.cat(embeds, dim=-1).to(dtype=x.dtype)

    def forward(self, x, context, t_mod, freqs, camera_embedding: Optional[torch.Tensor]=None, qk_bias: Optional[torch.Tensor]=None):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2), shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2))
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        if qk_bias is not None and self.coord_encoder is not None:
            coord_validity = qk_bias[..., -1:]
            coord_feat = self._coord_sincos_embed(qk_bias[..., :-1], self.coord_qk_sincos_multires)
            qk_bias = self.coord_encoder(coord_feat.to(dtype=x.dtype)) * coord_validity
        cam_encoder = self.cam_encoder_hr if self.cam_encoder_hr is not None else self.cam_encoder
        if camera_embedding is not None and cam_encoder is not None:
            cam_bias = cam_encoder(camera_embedding)
            if self.camera_qk_injection:
                qk_bias = cam_bias if qk_bias is None else qk_bias + cam_bias
            else:
                input_x = input_x + cam_bias
        residual = self.self_attn(input_x, freqs, qk_bias=qk_bias)
        if self.projector is not None:
            residual = self.projector(residual)
        x = self.gate(x, gate_msa, residual)
        x = x + self.cross_attn(self.norm3(x), context)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = self.gate(x, gate_mlp, self.ffn(input_x))
        return x

class MLP(torch.nn.Module):

    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = torch.nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, in_dim), nn.GELU(), nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim))
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            emb_pos = self.emb_pos.to(dtype=x.dtype, device=x.device)
            if emb_pos.shape[1] != x.shape[1]:
                emb_pos = F.interpolate(emb_pos.transpose(1, 2), size=x.shape[1], mode='linear', align_corners=False).transpose(1, 2)
            x = x + emb_pos
        return self.proj(x)

class FrameConcatLatentEncoder(nn.Module):

    def __init__(self, wan_patch_embedding: nn.Conv3d, dim: int, patch_size: Tuple[int, int, int], device=None, dtype=None, mask_in_channels: int=4 * 8 * 8, warp_coord_in_channels: int=0, source_coord_in_channels: int=0, interleaved_tokens: bool=False, source_embedding_channels: int=16, enable_warp_rgb_embedding: Optional[bool]=None, warp_y_mask_embedding: bool=False, warp_dropout_use_learned_null: bool=False, source_dropout_use_learned_null: bool=False, source_mask_use_learned_null: bool=False):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.mask_in_channels = mask_in_channels
        self.warp_coord_in_channels = int(warp_coord_in_channels)
        self.source_coord_in_channels = int(source_coord_in_channels)
        self.interleaved_tokens = bool(interleaved_tokens)
        self.source_embedding_channels = int(source_embedding_channels)
        if self.source_embedding_channels not in (16, 36):
            raise ValueError(f'source_embedding_channels must be 16 or 36, got {self.source_embedding_channels}.')
        if self.source_embedding_channels == 36 and wan_patch_embedding.in_channels < 36:
            raise ValueError(f'36-channel frame-concat source embedding requires an I2V base patch_embedding (>=36 in_channels); got {wan_patch_embedding.in_channels}.')
        self.enable_warp_rgb_embedding = self.warp_coord_in_channels <= 0 if enable_warp_rgb_embedding is None else bool(enable_warp_rgb_embedding)
        self.warp_y_mask_embedding = bool(warp_y_mask_embedding)
        self.warp_dropout_use_learned_null = bool(warp_dropout_use_learned_null)
        self.warp_null_embedding = None
        if self.warp_dropout_use_learned_null:
            self.warp_null_embedding = nn.Embedding(1, dim, device=device, dtype=dtype)
            nn.init.zeros_(self.warp_null_embedding.weight)
        self.source_dropout_use_learned_null = bool(source_dropout_use_learned_null)
        self.source_mask_use_learned_null = bool(source_mask_use_learned_null)
        self.source_null_embedding = None
        if self.source_dropout_use_learned_null:
            self.source_null_embedding = nn.Embedding(1, dim, device=device, dtype=dtype)
            nn.init.zeros_(self.source_null_embedding.weight)
        self.segment_embedding = nn.Parameter(torch.zeros(3, dim, device=device, dtype=dtype)) if self.interleaved_tokens else None
        self.target_patch_embedding = None
        if wan_patch_embedding.in_channels != 16:
            self.target_patch_embedding = self._init_patch_embedding(wan_patch_embedding, 16, device=device, dtype=dtype)
        self.source_patch_embedding = self._init_patch_embedding(wan_patch_embedding, self.source_embedding_channels, device=device, dtype=dtype)
        self.warp_patch_embedding = None
        if self.enable_warp_rgb_embedding:
            self.warp_patch_embedding = self._init_patch_embedding(wan_patch_embedding, 16, device=device, dtype=dtype)
        self.source_mask_patch_embedding = None
        if self.source_embedding_channels == 16:
            self.source_mask_patch_embedding = self._init_patch_embedding(wan_patch_embedding, mask_in_channels, device=device, dtype=dtype, zero_init=True)
        self.warp_y_mask_latent_embedding = None
        if self.warp_y_mask_embedding:
            self.warp_y_mask_latent_embedding = nn.Conv3d(mask_in_channels, 16, kernel_size=1, stride=1, device=device, dtype=dtype)
            nn.init.zeros_(self.warp_y_mask_latent_embedding.weight)
            if self.warp_y_mask_latent_embedding.bias is not None:
                nn.init.zeros_(self.warp_y_mask_latent_embedding.bias)
        self.warp_mask_patch_embedding = None
        if self.enable_warp_rgb_embedding or self.warp_coord_in_channels > 0:
            self.warp_mask_patch_embedding = self._init_patch_embedding(wan_patch_embedding, mask_in_channels, device=device, dtype=dtype, zero_init=True)
        self.warp_coord_patch_embedding = None
        if self.warp_coord_in_channels > 0:
            self.warp_coord_patch_embedding = self._init_patch_embedding(wan_patch_embedding, self.warp_coord_in_channels, device=device, dtype=dtype, zero_init=True)
        self.source_coord_patch_embedding = None
        if self.source_coord_in_channels > 0:
            self.source_coord_patch_embedding = self._init_patch_embedding(wan_patch_embedding, self.source_coord_in_channels, device=device, dtype=dtype, zero_init=True)

    def _init_patch_embedding(self, wan_patch_embedding: nn.Conv3d, in_channels: int, *, device=None, dtype=None, zero_init: bool=False):
        patch_embedding = nn.Conv3d(in_channels, self.dim, kernel_size=self.patch_size, stride=self.patch_size).to(device=device, dtype=dtype)
        if zero_init:
            nn.init.zeros_(patch_embedding.weight)
            if patch_embedding.bias is not None:
                nn.init.zeros_(patch_embedding.bias)
            return patch_embedding
        with torch.no_grad():
            patch_embedding.weight.zero_()
            copy_channels = min(in_channels, wan_patch_embedding.weight.shape[1])
            patch_embedding.weight[:, :copy_channels].copy_(wan_patch_embedding.weight[:, :copy_channels].to(device=device, dtype=dtype))
            if patch_embedding.bias is not None:
                if wan_patch_embedding.bias is not None:
                    patch_embedding.bias.copy_(wan_patch_embedding.bias.to(device=device, dtype=dtype))
                else:
                    patch_embedding.bias.zero_()
        return patch_embedding

    def _build_source_patch_input(self, source_latents: torch.Tensor, source_mask_latents: Optional[torch.Tensor]) -> torch.Tensor:
        if self.source_embedding_channels == 16:
            return source_latents
        if source_latents.shape[1] != 16:
            raise ValueError(f'36-channel source embedding expects 16-channel source latents, got {source_latents.shape[1]}.')
        if source_mask_latents is None:
            source_i2v_mask = torch.ones(source_latents.shape[0], 4, *source_latents.shape[2:], device=source_latents.device, dtype=source_latents.dtype)
        else:
            if source_mask_latents.shape[1] % 4 != 0:
                raise ValueError(f'Packed source mask channels must be divisible by 4 for the 36-channel Wan I2V source layout, got {source_mask_latents.shape[1]}.')
            if source_mask_latents.shape[0] != source_latents.shape[0] or source_mask_latents.shape[2:] != source_latents.shape[2:]:
                raise ValueError(f'Packed source mask shape must match source latent batch/time/spatial dimensions: source={tuple(source_latents.shape)}, mask={tuple(source_mask_latents.shape)}.')
            source_i2v_mask = source_mask_latents.reshape(source_mask_latents.shape[0], 4, source_mask_latents.shape[1] // 4, *source_mask_latents.shape[2:]).mean(dim=2)
            source_i2v_mask = source_i2v_mask.to(device=source_latents.device, dtype=source_latents.dtype).clamp(0, 1)
        return torch.cat([source_latents, source_i2v_mask, source_latents], dim=1)

    @staticmethod
    def _expand_drop_mask(drop_mask: Optional[torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
        if drop_mask is None:
            drop_mask = torch.zeros(reference.shape[0], device=reference.device, dtype=torch.bool)
        else:
            drop_mask = torch.as_tensor(drop_mask, device=reference.device, dtype=torch.bool)
            if drop_mask.ndim == 0:
                drop_mask = drop_mask.reshape(1)
            if drop_mask.ndim == 1:
                if drop_mask.numel() == 1:
                    drop_mask = drop_mask.expand(reference.shape[0])
                elif drop_mask.numel() != reference.shape[0]:
                    if reference.shape[0] % drop_mask.numel() != 0:
                        raise ValueError(f'Buffer dropout mask batch {drop_mask.numel()} does not match token batch {reference.shape[0]}.')
                    drop_mask = drop_mask.repeat(reference.shape[0] // drop_mask.numel())
                return drop_mask.view(reference.shape[0], 1, 1, 1, 1)
            if drop_mask.ndim == 4:
                drop_mask = drop_mask.unsqueeze(1)
            if drop_mask.ndim != 5 or drop_mask.shape[1] != 1:
                raise ValueError(f'Spatial dropout mask must have shape [B, 1, F, H, W] or [B, F, H, W], got {tuple(drop_mask.shape)}.')
            if drop_mask.shape[0] != reference.shape[0]:
                if reference.shape[0] % drop_mask.shape[0] != 0:
                    raise ValueError(f'Spatial dropout mask batch {drop_mask.shape[0]} does not match token batch {reference.shape[0]}.')
                drop_mask = drop_mask.repeat(reference.shape[0] // drop_mask.shape[0], 1, 1, 1, 1)
            if drop_mask.shape[2:] != reference.shape[2:]:
                raise ValueError(f'Spatial dropout mask grid {tuple(drop_mask.shape[2:])} does not match token grid {tuple(reference.shape[2:])}.')
            return drop_mask
        return drop_mask.view(reference.shape[0], 1, 1, 1, 1)

    def build_source_null_mask(self, source_mask_latents: Optional[torch.Tensor], source_drop_mask: Optional[torch.Tensor]=None) -> Optional[torch.Tensor]:
        """Combine whole-source dropout with invalid source-mask token locations."""
        if not self.source_mask_use_learned_null or source_mask_latents is None:
            return source_drop_mask
        if source_mask_latents.ndim != 5:
            raise ValueError(f'source_mask_latents must have shape [B, C, F, H, W], got {tuple(source_mask_latents.shape)}.')
        invalid_latent = (source_mask_latents < 0.5).any(dim=1, keepdim=True)
        spatial_drop_mask = F.max_pool3d(invalid_latent.to(dtype=torch.float32), kernel_size=self.patch_size, stride=self.patch_size).to(dtype=torch.bool)
        whole_drop_mask = self._expand_drop_mask(source_drop_mask, spatial_drop_mask)
        return spatial_drop_mask | whole_drop_mask

    def mask_dropped_buffer_tokens(self, tokens: torch.Tensor, drop_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Remove geometry Q/K/value contributions for samples using the null buffer."""
        mask = self._expand_drop_mask(drop_mask, tokens)
        return torch.where(mask, torch.zeros_like(tokens), tokens)

    def _replace_target_buffer_with_null(self, target_patch_embedding: nn.Module, target_latents: torch.Tensor, target_tokens: torch.Tensor, drop_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if self.warp_null_embedding is None:
            return target_tokens
        if target_latents.shape[1] <= 16:
            raise ValueError('Learned-null warp dropout requires the frame-concat warp-as-y target [noisy(16) | mask | warp], but received a 16-channel target.')
        buffer_free_latents = torch.cat([target_latents[:, :16], torch.zeros_like(target_latents[:, 16:])], dim=1)
        buffer_free_tokens = target_patch_embedding(buffer_free_latents)
        null_index = torch.zeros(1, device=target_tokens.device, dtype=torch.long)
        null_delta = self.warp_null_embedding(null_index).view(1, -1, 1, 1, 1).to(dtype=target_tokens.dtype)
        null_target_tokens = buffer_free_tokens + null_delta
        mask = self._expand_drop_mask(drop_mask, target_tokens)
        return torch.where(mask, null_target_tokens, target_tokens)

    def _replace_source_with_null(self, source_patch_input: torch.Tensor, source_tokens: torch.Tensor, drop_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if self.source_null_embedding is None:
            return source_tokens
        null_source_tokens = self.source_patch_embedding(torch.zeros_like(source_patch_input))
        null_index = torch.zeros(1, device=source_tokens.device, dtype=torch.long)
        null_delta = self.source_null_embedding(null_index).view(1, -1, 1, 1, 1).to(dtype=source_tokens.dtype)
        null_source_tokens = null_source_tokens + null_delta
        mask = self._expand_drop_mask(drop_mask, source_tokens)
        return torch.where(mask, null_source_tokens, source_tokens)

    def forward(self, wan_patch_embedding: nn.Conv3d, target_latents: torch.Tensor, source_latents: Optional[torch.Tensor]=None, source_coord_latents: Optional[torch.Tensor]=None, source_mask_latents: Optional[torch.Tensor]=None, warped_latents: Optional[torch.Tensor]=None, warp_mask_latents: Optional[torch.Tensor]=None, warp_y_mask_latents: Optional[torch.Tensor]=None, warp_coord_latents: Optional[torch.Tensor]=None, warp_as_target_condition: bool=False, coord_qk_injection: bool=False, return_qk_bias: bool=False, warp_drop_mask: Optional[torch.Tensor]=None, source_drop_mask: Optional[torch.Tensor]=None, qk_bias_channels: Optional[int]=None):
        target_in_channels = target_latents.shape[1]
        if target_in_channels == 16:
            target_patch_embedding = self.target_patch_embedding or wan_patch_embedding
        else:
            _wpe = getattr(wan_patch_embedding, 'module', wan_patch_embedding)
            _in_ch = getattr(_wpe, 'in_channels', None)
            if _in_ch is not None and _in_ch != target_in_channels:
                raise ValueError(f'Frame-concat target has {target_in_channels} channels but the base patch_embedding accepts {_in_ch}. The warp-as-y target (i2v_warp_y_concat_source) requires an I2V base patch_embedding.')
            target_patch_embedding = wan_patch_embedding
        target_patch_input = target_latents
        if self.warp_y_mask_embedding:
            if target_in_channels != 36 or target_latents.shape[1] - 20 != 16:
                raise ValueError('warp-y mask embedding requires the 36-channel [noisy16 | mask4 | warp16] target.')
            if self.warp_y_mask_latent_embedding is None:
                raise RuntimeError('warp-y mask latent embedding was not initialized')
            if warp_y_mask_latents is None:
                raise ValueError('warp-y mask embedding is enabled but packed RGB validity was not provided.')
            warp_mask_delta = self.warp_y_mask_latent_embedding(warp_y_mask_latents)
            if warp_mask_delta.shape != target_latents[:, 20:36].shape:
                raise ValueError(f'warp-y mask latent embedding shape does not match the warp16 branch: delta={tuple(warp_mask_delta.shape)}, warp={tuple(target_latents[:, 20:36].shape)}.')
            target_patch_input = torch.cat([target_latents[:, :20], target_latents[:, 20:36] + warp_mask_delta], dim=1)
        target_tokens = target_patch_embedding(target_patch_input)
        target_tokens = self._replace_target_buffer_with_null(target_patch_embedding, target_patch_input, target_tokens, warp_drop_mask)
        segments = [target_tokens]
        segment_ids = [0]

        def _zero_qk_bias(reference: torch.Tensor) -> torch.Tensor:
            if qk_bias_channels is None or int(qk_bias_channels) == int(reference.shape[1]):
                return torch.zeros_like(reference)
            return reference.new_zeros((reference.shape[0], int(qk_bias_channels)) + tuple(reference.shape[2:]))
        if coord_qk_injection and qk_bias_channels is not None and (warp_coord_latents is not None or source_coord_latents is not None):
            raise ValueError('qk_bias_channels is only valid on the standalone coord QK path; the in-encoder coord patch embeddings produce dim-wide tokens and cannot be mixed with it.')
        qk_bias_segments = [_zero_qk_bias(target_tokens)] if coord_qk_injection else None
        if warped_latents is not None:
            if self.warp_patch_embedding is None:
                raise ValueError('warped_latents provided but RGB warp patch embedding is disabled')
            warped_tokens = self.warp_patch_embedding(warped_latents)
            if self.warp_mask_patch_embedding is None:
                raise ValueError('warped_latents provided but warp mask patch embedding is disabled')
            if warp_mask_latents is None:
                warp_mask_latents = torch.zeros(warped_latents.shape[0], self.mask_in_channels, warped_latents.shape[2], warped_latents.shape[3], warped_latents.shape[4], device=warped_latents.device, dtype=warped_latents.dtype)
            warped_tokens = warped_tokens + self.warp_mask_patch_embedding(warp_mask_latents)
            if warp_as_target_condition:
                segments[0] = segments[0] + warped_tokens
            else:
                segments.append(warped_tokens)
                segment_ids.append(1)
                if qk_bias_segments is not None:
                    qk_bias_segments.append(_zero_qk_bias(warped_tokens))
        if warp_coord_latents is not None:
            if self.warp_coord_patch_embedding is None:
                raise ValueError('warp_coord_latents provided but warp coordinate conditioning is not enabled')
            coord_tokens = self.warp_coord_patch_embedding(warp_coord_latents)
            if self.warp_mask_patch_embedding is None:
                raise ValueError('warp_coord_latents provided but warp mask patch embedding is disabled')
            if warp_mask_latents is None:
                warp_mask_latents = torch.zeros(warp_coord_latents.shape[0], self.mask_in_channels, warp_coord_latents.shape[2], warp_coord_latents.shape[3], warp_coord_latents.shape[4], device=warp_coord_latents.device, dtype=warp_coord_latents.dtype)
            coord_tokens = coord_tokens + self.warp_mask_patch_embedding(warp_mask_latents)
            if self.warp_null_embedding is not None:
                coord_tokens = self.mask_dropped_buffer_tokens(coord_tokens, warp_drop_mask)
            if coord_qk_injection:
                if warp_as_target_condition:
                    qk_bias_segments[0] = qk_bias_segments[0] + coord_tokens
                elif warped_latents is not None and qk_bias_segments is not None and (len(qk_bias_segments) > 1):
                    qk_bias_segments[-1] = qk_bias_segments[-1] + coord_tokens
                else:
                    segments.append(torch.zeros_like(coord_tokens))
                    segment_ids.append(1)
                    qk_bias_segments.append(coord_tokens)
            elif warp_as_target_condition:
                segments[0] = segments[0] + coord_tokens
            else:
                segments.append(coord_tokens)
                segment_ids.append(1)
                if qk_bias_segments is not None:
                    qk_bias_segments.append(_zero_qk_bias(coord_tokens))
        if source_latents is not None:
            source_drop_mask = self.build_source_null_mask(source_mask_latents, source_drop_mask)
            source_patch_input = self._build_source_patch_input(source_latents, source_mask_latents)
            source_tokens = self.source_patch_embedding(source_patch_input)
            source_qk_bias = None
            if source_coord_latents is not None:
                if self.source_coord_patch_embedding is None:
                    raise ValueError('source_coord_latents provided but source coordinate conditioning is not enabled')
                source_coord_tokens = self.source_coord_patch_embedding(source_coord_latents)
                if self.source_null_embedding is None and self.warp_null_embedding is not None:
                    source_coord_tokens = self.mask_dropped_buffer_tokens(source_coord_tokens, warp_drop_mask)
                if coord_qk_injection:
                    source_qk_bias = source_coord_tokens
                else:
                    source_tokens = source_tokens + source_coord_tokens
            if self.source_embedding_channels == 16:
                if source_mask_latents is None:
                    source_mask_latents = torch.zeros(source_latents.shape[0], self.mask_in_channels, source_latents.shape[2], source_latents.shape[3], source_latents.shape[4], device=source_latents.device, dtype=source_latents.dtype)
                source_mask_tokens = self.source_mask_patch_embedding(source_mask_latents)
                if coord_qk_injection and source_qk_bias is not None:
                    source_qk_bias = source_qk_bias + source_mask_tokens
                else:
                    source_tokens = source_tokens + source_mask_tokens
            source_tokens = self._replace_source_with_null(source_patch_input, source_tokens, source_drop_mask)
            if source_qk_bias is not None and self.source_null_embedding is not None:
                source_qk_bias = self.mask_dropped_buffer_tokens(source_qk_bias, source_drop_mask)
            segments.append(source_tokens)
            segment_ids.append(2)
            if qk_bias_segments is not None:
                qk_bias_segments.append(source_qk_bias if source_qk_bias is not None else _zero_qk_bias(source_tokens))
        if self.segment_embedding is not None:
            segments = [segment + self.segment_embedding[segment_id].view(1, -1, 1, 1, 1).to(device=segment.device, dtype=segment.dtype) for segment, segment_id in zip(segments, segment_ids)]
        target_grid_size = target_tokens.shape[2:]
        target_token_count = target_tokens.shape[2] * target_tokens.shape[3] * target_tokens.shape[4]
        if return_qk_bias:
            return (segments, target_grid_size, target_token_count, qk_bias_segments)
        return (segments, target_grid_size, target_token_count)

class Head(nn.Module):

    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim ** 0.5)

    def forward(self, x, t_mod):
        if len(t_mod.shape) == 3:
            shift, scale = (self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device) + t_mod.unsqueeze(2)).chunk(2, dim=2)
            x = self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))
        else:
            shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(2, dim=1)
            x = self.head(self.norm(x) * (1 + scale) + shift)
        return x

class WanModel(torch.nn.Module):

    def __init__(self, dim: int, in_dim: int, ffn_dim: int, out_dim: int, text_dim: int, freq_dim: int, eps: float, patch_size: Tuple[int, int, int], num_heads: int, num_layers: int, has_image_input: bool, has_image_pos_emb: bool=False, has_ref_conv: bool=False, separated_timestep: bool=False, require_clip_embedding: bool=True, fuse_vae_embedding_in_latents: bool=False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.in_dim = in_dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size
        self.separated_timestep = separated_timestep
        self.require_clip_embedding = require_clip_embedding
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps) for _ in range(num_layers)])
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)
        if has_image_input:
            self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)
        if has_ref_conv:
            self.ref_conv = nn.Conv2d(16, dim, kernel_size=(2, 2), stride=(2, 2))
        self.has_image_pos_emb = has_image_pos_emb
        self.has_ref_conv = has_ref_conv
        self.frame_concat_enabled = False
        self.frame_concat_interleaved_tokens = False
        self.frame_concat_source_embedding_channels = 16
        self.coord_qk_injection = False
        self.coord_qk_encoder = None
        self.coord_qk_sincos_multires = 2
        self.coord_qk_use_mask = False
        self.coord_qk_per_block = False
        self.coord_qk_feature_channels = 0
        self.camera_conditioning_enabled = False
        self.camera_in_dim = 6
        self.frame_concat_positional_embedding_offset = 0
        self.i2v_warp_y_concat_source = False
        self.i2v_warp_y_use_occ_mask = False
        self.frame_concat_warp_y_mask_embedding = False
        self.frame_concat_per_segment_camera = False
        self.frame_concat_relative_camera = False
        self.frame_concat_latent_encoder = None

    def patchify(self, x: torch.Tensor):
        x = self.patch_embedding(x)
        return x

    @staticmethod
    def _coord_sincos_embed(x: torch.Tensor, multires: int=2) -> torch.Tensor:
        embeds = []
        x_float = x.float()
        for i in range(int(multires)):
            freq = 2.0 ** i * math.pi
            embeds.append(torch.sin(x_float * freq))
            embeds.append(torch.cos(x_float * freq))
        return torch.cat(embeds, dim=1).to(dtype=x.dtype)

    def set_coord_qk_conditioning(self, enable: bool=True, coord_in_channels: int=3 * 4 * 8 * 8, device=None, dtype=None, sincos_multires: int=2, use_mask: bool=False, per_block: bool=False, squeeze_dim: int=256, zero_init: bool=False):
        """Coord (correspondence) -> Q/K bias.

        Two mutually exclusive encoders:
        - Shared (``per_block=False``): one ``Linear(12288, dim)`` on the model; the same
          bias tensor is reused by every block.
        - Lyra2-aligned (``per_block=True``): each block owns
          ``Linear(12288, squeeze_dim) -> Linear(squeeze_dim, dim)`` (both bias-free). The output
          layer is zero-initialized, so the path initially contributes no bias.

        ``zero_init`` only affects the shared encoder.
        """
        if device is None:
            device = next(self.parameters()).device
        if dtype is None:
            dtype = next(self.parameters()).dtype
        self.coord_qk_injection = bool(enable)
        self.coord_qk_sincos_multires = int(sincos_multires)
        self.coord_qk_use_mask = bool(use_mask)
        self.coord_qk_per_block = bool(enable) and bool(per_block)
        patch_volume = int(self.patch_size[0] * self.patch_size[1] * self.patch_size[2])
        self.coord_qk_feature_channels = int(coord_in_channels) * patch_volume
        if not enable:
            self.coord_qk_encoder = None
            self.coord_qk_use_mask = False
            self.coord_qk_per_block = False
            for block in self.blocks:
                block.coord_encoder = None
                block.coord_qk_sincos_multires = 0
            return
        embed_channels = int(coord_in_channels) * 2 * int(sincos_multires)
        encoder_in_features = embed_channels * patch_volume
        std = 1.0 / self.dim ** 0.5
        if self.coord_qk_per_block:
            self.coord_qk_encoder = None
            for block in self.blocks:
                encoder = nn.Sequential(nn.Linear(encoder_in_features, int(squeeze_dim), bias=False), nn.Linear(int(squeeze_dim), self.dim, bias=False)).to(device=device, dtype=dtype)
                nn.init.trunc_normal_(encoder[0].weight, std=std, a=-3 * std, b=3 * std)
                nn.init.zeros_(encoder[1].weight)
                block.coord_encoder = encoder
                block.coord_qk_sincos_multires = int(sincos_multires)
            return
        for block in self.blocks:
            block.coord_encoder = None
            block.coord_qk_sincos_multires = 0
        self.coord_qk_encoder = nn.Linear(encoder_in_features, self.dim).to(device=device, dtype=dtype)
        if zero_init:
            nn.init.zeros_(self.coord_qk_encoder.weight)
        else:
            nn.init.trunc_normal_(self.coord_qk_encoder.weight, std=std, a=-3 * std, b=3 * std)
        if self.coord_qk_encoder.bias is not None:
            nn.init.zeros_(self.coord_qk_encoder.bias)

    def coord_qk_channels(self) -> int:
        """Channel width of the tensor that travels to the blocks as ``qk_bias``.

        Shared: an already-encoded bias (``dim``). Per-block: raw features plus one trailing
        validity channel. Callers building zero padding for non-coord token spans must use this
        instead of ``zeros_like(tokens)``.
        """
        if getattr(self, 'coord_qk_per_block', False):
            return int(self.coord_qk_feature_channels) + 1
        return int(self.dim)

    def coord_qk_features(self, warp_coord_latents: torch.Tensor, warp_mask_latents: Optional[torch.Tensor]=None) -> torch.Tensor:
        """Per-block mode: raw coord features + trailing validity channel, no encoding."""
        tokens, (f, h, w) = self.coord_qk_pixelshuffle(warp_coord_latents)
        if self.coord_qk_use_mask and warp_mask_latents is not None:
            mask_tokens, _ = self.coord_qk_pixelshuffle(warp_mask_latents.to(dtype=tokens.dtype))
            validity = mask_tokens.mean(dim=-1, keepdim=True).clamp(0, 1)
        else:
            validity = torch.ones_like(tokens[..., :1])
        tokens = torch.cat([tokens, validity], dim=-1)
        return rearrange(tokens, 'b (f h w) c -> b c f h w', f=f, h=h, w=w)

    def coord_qk_encode(self, warp_coord_latents: torch.Tensor, warp_mask_latents: Optional[torch.Tensor]=None) -> torch.Tensor:
        """Mode-agnostic entry point used by the pipeline."""
        if getattr(self, 'coord_qk_per_block', False):
            return self.coord_qk_features(warp_coord_latents, warp_mask_latents)
        return self.coord_qk_patchify(warp_coord_latents, warp_mask_latents)

    def coord_qk_pixelshuffle(self, coord_emb: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        pt, ph, pw = self.patch_size
        if coord_emb.shape[2] % pt != 0 or coord_emb.shape[3] % ph != 0 or coord_emb.shape[4] % pw != 0:
            raise ValueError(f'Coordinate Q/K pixelshuffle requires shape divisible by patch_size={self.patch_size}, got {tuple(coord_emb.shape)}')
        f, h, w = (coord_emb.shape[2] // pt, coord_emb.shape[3] // ph, coord_emb.shape[4] // pw)
        tokens = rearrange(coord_emb, 'b c (f pt) (h ph) (w pw) -> b (f h w) (c pt ph pw)', pt=pt, ph=ph, pw=pw)
        return (tokens, (f, h, w))

    def coord_qk_patchify(self, warp_coord_latents: torch.Tensor, warp_mask_latents: Optional[torch.Tensor]=None) -> torch.Tensor:
        if self.coord_qk_encoder is None:
            raise RuntimeError('coord_qk_patchify requires set_coord_qk_conditioning(enable=True).')
        coord_emb = self._coord_sincos_embed(warp_coord_latents, self.coord_qk_sincos_multires)
        coord_tokens, (f, h, w) = self.coord_qk_pixelshuffle(coord_emb)
        coord_tokens = coord_tokens.to(dtype=next(self.coord_qk_encoder.parameters()).dtype)
        bias_tokens = self.coord_qk_encoder(coord_tokens)
        if self.coord_qk_use_mask and warp_mask_latents is not None:
            mask_tokens, _ = self.coord_qk_pixelshuffle(warp_mask_latents.to(dtype=coord_tokens.dtype))
            validity_tokens = mask_tokens.mean(dim=-1, keepdim=True).clamp(0, 1)
            bias_tokens = bias_tokens * validity_tokens
        return rearrange(bias_tokens, 'b (f h w) c -> b c f h w', f=f, h=h, w=w)

    def set_frame_concat_mode(self, enable: bool=True, device=None, dtype=None, positional_embedding_offset: int=0, mask_in_channels: int=4 * 8 * 8, warp_coord_in_channels: int=0, source_coord_in_channels: int=0, interleaved_tokens: bool=False, source_embedding_channels: int=16, coord_qk_injection: bool=False, enable_warp_rgb_embedding: bool=True, i2v_warp_y_concat_source: bool=False, i2v_warp_y_use_occ_mask: bool=False, frame_concat_warp_y_mask_embedding: bool=False, warp_dropout_use_learned_null: bool=False, source_dropout_use_learned_null: bool=False, source_mask_use_learned_null: bool=False):
        if device is None:
            device = next(self.parameters()).device
        if dtype is None:
            dtype = next(self.parameters()).dtype
        self.frame_concat_enabled = enable
        self.frame_concat_interleaved_tokens = bool(interleaved_tokens)
        self.frame_concat_source_embedding_channels = int(source_embedding_channels)
        self.coord_qk_injection = bool(coord_qk_injection)
        self.frame_concat_positional_embedding_offset = int(positional_embedding_offset or 0)
        self.i2v_warp_y_concat_source = bool(i2v_warp_y_concat_source)
        self.i2v_warp_y_use_occ_mask = bool(i2v_warp_y_use_occ_mask)
        self.frame_concat_warp_y_mask_embedding = bool(frame_concat_warp_y_mask_embedding)
        if not enable:
            self.frame_concat_latent_encoder = None
            self.frame_concat_interleaved_tokens = False
            self.frame_concat_source_embedding_channels = 16
            self.coord_qk_injection = False
            self.i2v_warp_y_concat_source = False
            self.i2v_warp_y_use_occ_mask = False
            self.frame_concat_warp_y_mask_embedding = False
            return
        if self.i2v_warp_y_concat_source and self.patch_embedding.in_channels < 36:
            raise ValueError(f'set_frame_concat_mode(i2v_warp_y_concat_source=True) requires an I2V base patch_embedding (>=36 in_channels); got {self.patch_embedding.in_channels}.')
        if self.frame_concat_warp_y_mask_embedding and (not self.i2v_warp_y_concat_source):
            raise ValueError('frame_concat_warp_y_mask_embedding requires i2v_warp_y_concat_source=True.')
        if self.frame_concat_source_embedding_channels not in (16, 36):
            raise ValueError(f'set_frame_concat_mode(source_embedding_channels=...) accepts only 16 or 36, got {self.frame_concat_source_embedding_channels}.')
        if self.frame_concat_source_embedding_channels == 36 and self.patch_embedding.in_channels < 36:
            raise ValueError(f'36-channel frame-concat source embedding requires an I2V base patch_embedding (>=36 in_channels); got {self.patch_embedding.in_channels}.')
        if source_mask_use_learned_null and (not source_dropout_use_learned_null):
            raise ValueError('set_frame_concat_mode(source_mask_use_learned_null=True) requires source_dropout_use_learned_null=True so spatial holes and whole-source dropout share one source-null embedding.')
        if warp_dropout_use_learned_null and (not self.i2v_warp_y_concat_source):
            raise ValueError('Learned-null warp dropout currently requires i2v_warp_y_concat_source=True so only the 4D-buffer contribution, not the noisy target latent, is replaced.')
        self.frame_concat_latent_encoder = FrameConcatLatentEncoder(wan_patch_embedding=self.patch_embedding, dim=self.dim, patch_size=self.patch_size, device=device, dtype=dtype, mask_in_channels=mask_in_channels, warp_coord_in_channels=warp_coord_in_channels, source_coord_in_channels=source_coord_in_channels, interleaved_tokens=self.frame_concat_interleaved_tokens, source_embedding_channels=self.frame_concat_source_embedding_channels, enable_warp_rgb_embedding=enable_warp_rgb_embedding, warp_y_mask_embedding=self.frame_concat_warp_y_mask_embedding, warp_dropout_use_learned_null=warp_dropout_use_learned_null, source_dropout_use_learned_null=source_dropout_use_learned_null, source_mask_use_learned_null=source_mask_use_learned_null)

    def set_camera_conditioning(self, enable: bool=True, device=None, dtype=None, camera_qk_injection: bool=False, cam_in_dim: int=6):
        """Per-block camera (Plucker) -> Q/K bias.

        ``cam_in_dim == 6`` uses one ray sampled per DiT token,
        encoded by ``blocks[i].cam_encoder``. Anything wider is the Lyra2-aligned full-resolution
        path (all patch_h*patch_w pixel rays packed per token), encoded by
        ``blocks[i].cam_encoder_hr``. Separate attributes distinguish the two parameter shapes.
        Both encoders are zero-initialized.
        """
        if device is None:
            device = next(self.parameters()).device
        if dtype is None:
            dtype = next(self.parameters()).dtype
        cam_in_dim = int(cam_in_dim)
        use_hr = cam_in_dim != 6
        self.camera_conditioning_enabled = enable
        self.camera_qk_injection = bool(camera_qk_injection)
        self.camera_in_dim = cam_in_dim if enable else 6
        if use_hr and (not bool(camera_qk_injection)):
            raise ValueError('Full-resolution camera rays require camera_qk_injection=True.')
        for block in self.blocks:
            block.camera_qk_injection = bool(camera_qk_injection)
            if not enable:
                block.cam_encoder = None
                block.cam_encoder_hr = None
                block.projector = None
                block.camera_qk_injection = False
                continue
            if use_hr:
                block.cam_encoder = None
                block.cam_encoder_hr = nn.Linear(cam_in_dim, self.dim, bias=False).to(device=device, dtype=dtype)
                nn.init.zeros_(block.cam_encoder_hr.weight)
            else:
                block.cam_encoder_hr = None
                block.cam_encoder = nn.Linear(6, self.dim).to(device=device, dtype=dtype)
                nn.init.zeros_(block.cam_encoder.weight)
                nn.init.zeros_(block.cam_encoder.bias)
            if bool(camera_qk_injection):
                block.projector = None
            else:
                block.projector = nn.Linear(self.dim, self.dim).to(device=device, dtype=dtype)
                with torch.no_grad():
                    block.projector.weight.copy_(torch.eye(self.dim, device=device, dtype=dtype))
                    block.projector.bias.zero_()

    def frame_concat_patchify(self, target_latents: torch.Tensor, source_latents: Optional[torch.Tensor]=None, source_coord_latents: Optional[torch.Tensor]=None, source_mask_latents: Optional[torch.Tensor]=None, warped_latents: Optional[torch.Tensor]=None, warp_mask_latents: Optional[torch.Tensor]=None, warp_coord_latents: Optional[torch.Tensor]=None, occ_mask_latents: Optional[torch.Tensor]=None, warp_as_target_condition: bool=False, return_qk_bias: bool=False, warp_drop_mask: Optional[torch.Tensor]=None, source_drop_mask: Optional[torch.Tensor]=None):
        if not self.frame_concat_enabled:
            raise RuntimeError('frame_concat_patchify requires set_frame_concat_mode(enable=True).')
        segments, target_grid_size, target_token_count, qk_bias_segments = self.frame_concat_latent_encoder(self.patch_embedding, target_latents=target_latents, source_latents=source_latents, source_coord_latents=source_coord_latents, source_mask_latents=source_mask_latents, warped_latents=warped_latents, warp_mask_latents=warp_mask_latents, warp_y_mask_latents=occ_mask_latents, warp_coord_latents=warp_coord_latents, warp_as_target_condition=warp_as_target_condition, coord_qk_injection=self.coord_qk_injection, return_qk_bias=True, warp_drop_mask=warp_drop_mask, source_drop_mask=source_drop_mask, qk_bias_channels=self.coord_qk_channels() if self.coord_qk_per_block else None)
        if self.frame_concat_interleaved_tokens:
            first_shape = segments[0].shape
            if any((segment.shape != first_shape for segment in segments)):
                raise ValueError('Interleaved frame-concat requires all token segments to share shape.')
            x = torch.stack(segments, dim=3).flatten(2, 3)
            qk_bias = torch.stack(qk_bias_segments, dim=3).flatten(2, 3) if qk_bias_segments is not None else None
        else:
            x = torch.cat(segments, dim=2)
            qk_bias = torch.cat(qk_bias_segments, dim=2) if qk_bias_segments is not None else None
        if return_qk_bias:
            return (x, target_grid_size, target_token_count, len(segments), qk_bias)
        return (x, target_grid_size, target_token_count, len(segments))

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)', f=grid_size[0], h=grid_size[1], w=grid_size[2], x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2])

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor, clip_feature: Optional[torch.Tensor]=None, y: Optional[torch.Tensor]=None, use_gradient_checkpointing: bool=False, use_gradient_checkpointing_offload: bool=False, **kwargs):
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)
        if self.has_image_input:
            x = torch.cat([x, y], dim=1)
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)
        x, (f, h, w) = self.patchify(x)
        freqs = torch.cat([self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1), self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1), self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

        def create_custom_forward(module):

            def custom_forward(*inputs):
                return module(*inputs)
            return custom_forward
        for block in self.blocks:
            if self.training and use_gradient_checkpointing:
                if use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        x = torch.utils.checkpoint.checkpoint(create_custom_forward(block), x, context, t_mod, freqs, use_reentrant=False)
                else:
                    x = torch.utils.checkpoint.checkpoint(create_custom_forward(block), x, context, t_mod, freqs, use_reentrant=False)
            else:
                x = block(x, context, t_mod, freqs)
        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x

    @staticmethod
    def state_dict_converter():
        return WanModelStateDictConverter()

class WanModelStateDictConverter:

    def __init__(self):
        pass

    def from_diffusers(self, state_dict):
        rename_dict = {'blocks.0.attn1.norm_k.weight': 'blocks.0.self_attn.norm_k.weight', 'blocks.0.attn1.norm_q.weight': 'blocks.0.self_attn.norm_q.weight', 'blocks.0.attn1.to_k.bias': 'blocks.0.self_attn.k.bias', 'blocks.0.attn1.to_k.weight': 'blocks.0.self_attn.k.weight', 'blocks.0.attn1.to_out.0.bias': 'blocks.0.self_attn.o.bias', 'blocks.0.attn1.to_out.0.weight': 'blocks.0.self_attn.o.weight', 'blocks.0.attn1.to_q.bias': 'blocks.0.self_attn.q.bias', 'blocks.0.attn1.to_q.weight': 'blocks.0.self_attn.q.weight', 'blocks.0.attn1.to_v.bias': 'blocks.0.self_attn.v.bias', 'blocks.0.attn1.to_v.weight': 'blocks.0.self_attn.v.weight', 'blocks.0.attn2.norm_k.weight': 'blocks.0.cross_attn.norm_k.weight', 'blocks.0.attn2.norm_q.weight': 'blocks.0.cross_attn.norm_q.weight', 'blocks.0.attn2.to_k.bias': 'blocks.0.cross_attn.k.bias', 'blocks.0.attn2.to_k.weight': 'blocks.0.cross_attn.k.weight', 'blocks.0.attn2.to_out.0.bias': 'blocks.0.cross_attn.o.bias', 'blocks.0.attn2.to_out.0.weight': 'blocks.0.cross_attn.o.weight', 'blocks.0.attn2.to_q.bias': 'blocks.0.cross_attn.q.bias', 'blocks.0.attn2.to_q.weight': 'blocks.0.cross_attn.q.weight', 'blocks.0.attn2.to_v.bias': 'blocks.0.cross_attn.v.bias', 'blocks.0.attn2.to_v.weight': 'blocks.0.cross_attn.v.weight', 'blocks.0.attn2.add_k_proj.bias': 'blocks.0.cross_attn.k_img.bias', 'blocks.0.attn2.add_k_proj.weight': 'blocks.0.cross_attn.k_img.weight', 'blocks.0.attn2.add_v_proj.bias': 'blocks.0.cross_attn.v_img.bias', 'blocks.0.attn2.add_v_proj.weight': 'blocks.0.cross_attn.v_img.weight', 'blocks.0.attn2.norm_added_k.weight': 'blocks.0.cross_attn.norm_k_img.weight', 'blocks.0.ffn.net.0.proj.bias': 'blocks.0.ffn.0.bias', 'blocks.0.ffn.net.0.proj.weight': 'blocks.0.ffn.0.weight', 'blocks.0.ffn.net.2.bias': 'blocks.0.ffn.2.bias', 'blocks.0.ffn.net.2.weight': 'blocks.0.ffn.2.weight', 'blocks.0.norm2.bias': 'blocks.0.norm3.bias', 'blocks.0.norm2.weight': 'blocks.0.norm3.weight', 'blocks.0.scale_shift_table': 'blocks.0.modulation', 'condition_embedder.text_embedder.linear_1.bias': 'text_embedding.0.bias', 'condition_embedder.text_embedder.linear_1.weight': 'text_embedding.0.weight', 'condition_embedder.text_embedder.linear_2.bias': 'text_embedding.2.bias', 'condition_embedder.text_embedder.linear_2.weight': 'text_embedding.2.weight', 'condition_embedder.time_embedder.linear_1.bias': 'time_embedding.0.bias', 'condition_embedder.time_embedder.linear_1.weight': 'time_embedding.0.weight', 'condition_embedder.time_embedder.linear_2.bias': 'time_embedding.2.bias', 'condition_embedder.time_embedder.linear_2.weight': 'time_embedding.2.weight', 'condition_embedder.time_proj.bias': 'time_projection.1.bias', 'condition_embedder.time_proj.weight': 'time_projection.1.weight', 'condition_embedder.image_embedder.ff.net.0.proj.bias': 'img_emb.proj.1.bias', 'condition_embedder.image_embedder.ff.net.0.proj.weight': 'img_emb.proj.1.weight', 'condition_embedder.image_embedder.ff.net.2.bias': 'img_emb.proj.3.bias', 'condition_embedder.image_embedder.ff.net.2.weight': 'img_emb.proj.3.weight', 'condition_embedder.image_embedder.norm1.bias': 'img_emb.proj.0.bias', 'condition_embedder.image_embedder.norm1.weight': 'img_emb.proj.0.weight', 'condition_embedder.image_embedder.norm2.bias': 'img_emb.proj.4.bias', 'condition_embedder.image_embedder.norm2.weight': 'img_emb.proj.4.weight', 'patch_embedding.bias': 'patch_embedding.bias', 'patch_embedding.weight': 'patch_embedding.weight', 'scale_shift_table': 'head.modulation', 'proj_out.bias': 'head.head.bias', 'proj_out.weight': 'head.head.weight'}
        state_dict_ = {}
        for name, param in state_dict.items():
            if name in rename_dict:
                state_dict_[rename_dict[name]] = param
            else:
                name_ = '.'.join(name.split('.')[:1] + ['0'] + name.split('.')[2:])
                if name_ in rename_dict:
                    name_ = rename_dict[name_]
                    name_ = '.'.join(name_.split('.')[:1] + [name.split('.')[1]] + name_.split('.')[2:])
                    state_dict_[name_] = param
        if hash_state_dict_keys(state_dict_) == 'cb104773c6c2cb6df4f9529ad5c60d0b':
            config = {'model_type': 't2v', 'patch_size': (1, 2, 2), 'text_len': 512, 'in_dim': 16, 'dim': 5120, 'ffn_dim': 13824, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 40, 'num_layers': 40, 'window_size': (-1, -1), 'qk_norm': True, 'cross_attn_norm': True, 'eps': 1e-06}
        elif hash_state_dict_keys(state_dict_) == '6bfcfb3b342cb286ce886889d519a77e':
            config = {'has_image_input': True, 'patch_size': [1, 2, 2], 'in_dim': 36, 'dim': 5120, 'ffn_dim': 13824, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 40, 'num_layers': 40, 'eps': 1e-06}
        else:
            config = {}
        return (state_dict_, config)

    def from_civitai(self, state_dict):
        state_dict = {name: param for name, param in state_dict.items() if name.split('.')[0] not in ['pose_patch_embedding', 'face_adapter', 'face_encoder', 'motion_encoder']}
        state_dict_ = {}
        for name, param in state_dict.items():
            if name.startswith('model.'):
                name = name[len('model.'):]
            state_dict_[name] = param
        state_dict = state_dict_
        if hash_state_dict_keys(state_dict) == '9269f8db9040a9d860eaca435be61814':
            config = {'has_image_input': False, 'patch_size': [1, 2, 2], 'in_dim': 16, 'dim': 1536, 'ffn_dim': 8960, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 12, 'num_layers': 30, 'eps': 1e-06}
        elif hash_state_dict_keys(state_dict) == 'aafcfd9672c3a2456dc46e1cb6e52c70':
            config = {'has_image_input': False, 'patch_size': [1, 2, 2], 'in_dim': 16, 'dim': 5120, 'ffn_dim': 13824, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 40, 'num_layers': 40, 'eps': 1e-06}
        elif hash_state_dict_keys(state_dict) == '6bfcfb3b342cb286ce886889d519a77e':
            config = {'has_image_input': True, 'patch_size': [1, 2, 2], 'in_dim': 36, 'dim': 5120, 'ffn_dim': 13824, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 40, 'num_layers': 40, 'eps': 1e-06}
        elif hash_state_dict_keys(state_dict) == '6d6ccde6845b95ad9114ab993d917893':
            config = {'has_image_input': True, 'patch_size': [1, 2, 2], 'in_dim': 36, 'dim': 1536, 'ffn_dim': 8960, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 12, 'num_layers': 30, 'eps': 1e-06}
        elif hash_state_dict_keys(state_dict) == '349723183fc063b2bfc10bb2835cf677':
            config = {'has_image_input': True, 'patch_size': [1, 2, 2], 'in_dim': 48, 'dim': 1536, 'ffn_dim': 8960, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 12, 'num_layers': 30, 'eps': 1e-06}
        elif hash_state_dict_keys(state_dict) == 'efa44cddf936c70abd0ea28b6cbe946c':
            config = {'has_image_input': True, 'patch_size': [1, 2, 2], 'in_dim': 48, 'dim': 5120, 'ffn_dim': 13824, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 40, 'num_layers': 40, 'eps': 1e-06}
        elif hash_state_dict_keys(state_dict) == '3ef3b1f8e1dab83d5b71fd7b617f859f':
            config = {'has_image_input': True, 'patch_size': [1, 2, 2], 'in_dim': 36, 'dim': 5120, 'ffn_dim': 13824, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 40, 'num_layers': 40, 'eps': 1e-06, 'has_image_pos_emb': True}
        elif hash_state_dict_keys(state_dict) == '70ddad9d3a133785da5ea371aae09504':
            config = {'has_image_input': True, 'patch_size': [1, 2, 2], 'in_dim': 48, 'dim': 1536, 'ffn_dim': 8960, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 12, 'num_layers': 30, 'eps': 1e-06, 'has_ref_conv': True}
        elif hash_state_dict_keys(state_dict) == '26bde73488a92e64cc20b0a7485b9e5b':
            config = {'has_image_input': True, 'patch_size': [1, 2, 2], 'in_dim': 48, 'dim': 5120, 'ffn_dim': 13824, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 40, 'num_layers': 40, 'eps': 1e-06, 'has_ref_conv': True}
        elif hash_state_dict_keys(state_dict) == '1f5ab7703c6fc803fdded85ff040c316':
            config = {'has_image_input': False, 'patch_size': [1, 2, 2], 'in_dim': 48, 'dim': 3072, 'ffn_dim': 14336, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 48, 'num_heads': 24, 'num_layers': 30, 'eps': 1e-06, 'separated_timestep': True, 'require_clip_embedding': False, 'fuse_vae_embedding_in_latents': True}
        elif hash_state_dict_keys(state_dict) == '5b013604280dd715f8457c6ed6d6a626':
            config = {'has_image_input': False, 'patch_size': [1, 2, 2], 'in_dim': 36, 'dim': 5120, 'ffn_dim': 13824, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 40, 'num_layers': 40, 'eps': 1e-06, 'require_clip_embedding': False}
        elif hash_state_dict_keys(state_dict) == '2267d489f0ceb9f21836532952852ee5':
            config = {'has_image_input': False, 'patch_size': [1, 2, 2], 'in_dim': 52, 'dim': 5120, 'ffn_dim': 13824, 'freq_dim': 256, 'text_dim': 4096, 'out_dim': 16, 'num_heads': 40, 'num_layers': 40, 'eps': 1e-06, 'has_ref_conv': True, 'require_clip_embedding': False}
        else:
            config = {}
        return (state_dict, config)
