# SPDX-License-Identifier: Apache-2.0
# Copyright [2023] [Zhongjie Duan]
# Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Portions adapted from DiffSynth-Studio's Wan video pipeline:
# https://github.com/modelscope/DiffSynth-Studio/blob/1313f4dd63d3e46d7dac532083f4886118641262/diffsynth/pipelines/wan_video_new.py
# Modified by NVIDIA for Rover: single-window inference, multiview conditioning,
# camera/coordinate guidance, and model loading and memory management.

from __future__ import annotations
import torch
from typing import Optional, TYPE_CHECKING
from einops import rearrange
from ..utils import PipelineUnit
from ..models.wan_video_dit import WanModel, RMSNorm, sinusoidal_embedding_1d
from ..models.wan_video_text_encoder import T5RelativeEmbedding, T5LayerNorm
from ..models.wan_video_vae import RMS_norm, CausalConv3d, Upsample
from ..vram_management import enable_vram_management, AutoWrappedModule, AutoWrappedLinear, WanAutoCastLayerNorm
from ..conditioning.camera import prepare_camera_embedding

from ..conditioning.frame_concat_utils import apply_frame_concat_stage_conditioning, build_frame_concat_freqs, pack_frame_concat_condition, pack_frame_concat_mask

if TYPE_CHECKING:
    from .rover import RoverPipeline

def prepare_condition_context_inputs(dit, context: torch.Tensor, clip_feature: Optional[torch.Tensor]=None) -> torch.Tensor:
    if clip_feature is not None and dit.require_clip_embedding:
        if clip_feature.shape[1] > 514:
            single_len = 514
            num_clips = clip_feature.shape[1] // single_len
            clip_parts = [dit.img_emb(clip_feature[:, i * single_len:(i + 1) * single_len]) for i in range(num_clips)]
            clip_embedding = torch.cat(clip_parts, dim=1)
        else:
            clip_embedding = dit.img_emb(clip_feature)
        context = torch.cat([clip_embedding, context], dim=1)
    return context

class ShapeChecker(PipelineUnit):

    def __init__(self):
        super().__init__(input_params=('height', 'width', 'num_frames'))

    def process(self, pipe: RoverPipeline, height, width, num_frames, **_unused):
        (height, width, num_frames) = pipe.check_resize_height_width(height, width, num_frames)
        return {'height': height, 'width': width, 'num_frames': num_frames}

class NoiseInitializer(PipelineUnit):

    def __init__(self):
        super().__init__(input_params=('height', 'width', 'num_frames', 'seed', 'rand_device'))

    def process(self, pipe: RoverPipeline, height, width, num_frames, seed, rand_device, **_unused):
        length = (num_frames - 1) // 4 + 1
        shape = (1, pipe.vae.model.z_dim, length, height // pipe.vae.upsampling_factor, width // pipe.vae.upsampling_factor)
        noise = pipe.generate_noise(shape, seed=seed, rand_device=rand_device)
        return {'noise': noise}

class PromptEmbedder(PipelineUnit):

    def __init__(self):
        super().__init__(separate_cfg=True, input_params_posi={'prompt': 'prompt', 'positive': 'positive'}, input_params_nega={'prompt': 'negative_prompt', 'positive': 'positive'}, onload_model_names=('text_encoder',))

    def process(self, pipe: RoverPipeline, prompt, positive, **_unused) -> dict:
        pipe.load_models_to_device(self.onload_model_names)
        prompt_emb = pipe.prompter.encode_prompt(prompt, positive=positive, device=pipe.device)
        return {'context': prompt_emb}

class CLIPImageEmbedder(PipelineUnit):

    def __init__(self):
        super().__init__(input_params=('reference_images',), onload_model_names=('image_encoder',))

    def process(self, pipe: RoverPipeline, reference_images, **_unused):
        if reference_images is None or pipe.image_encoder is None or (not pipe.dit.require_clip_embedding):
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        if reference_images.ndim == 4:
            reference_images = reference_images.unsqueeze(1)
        (B, N, C, H, W) = reference_images.shape
        clip_embeddings = []
        for i in range(N):
            single_image = reference_images[:, i, :, :, :]
            single_image = single_image.to(pipe.device)
            emb = pipe.image_encoder.encode_image([single_image])
            clip_embeddings.append(emb)
        clip_context = torch.cat(clip_embeddings, dim=1)
        clip_context = clip_context.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {'clip_feature': clip_context}

class MultiViewConditioner(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=(
                "height",
                "width",
                "input_c2ws",
                "target_c2ws",
                "input_Ks",
                "target_Ks",
                "input_depths",
                "latents",
                "context_frames",
                "source_mask",
                "source_coord_video",
                "warped_video",
                "warp_coord_video",
                "occ_mask",
                "rgb_occ_mask",
                "padding_type",
                "camera_sample_strategy",
            ),
            onload_model_names=("vae",),
        )

    def process(
        self,
        pipe: RoverPipeline,
        height,
        width,
        input_c2ws,
        target_c2ws,
        input_Ks,
        target_Ks,
        input_depths,
        latents,
        context_frames,
        source_mask,
        source_coord_video,
        warped_video,
        warp_coord_video,
        occ_mask,
        padding_type,
        camera_sample_strategy,
        rgb_occ_mask=None,
        **_unused,
    ):
        pipe.load_models_to_device(self.onload_model_names)
        anchor_inverse = torch.linalg.inv(
            target_c2ws[0].to(device=pipe.device, dtype=torch.float32)
        )

        def camera_features(cameras, intrinsics):
            relative = [
                (
                    anchor_inverse @ camera.to(device=pipe.device, dtype=torch.float32)
                ).to(camera.dtype)
                for camera in cameras
            ]
            return prepare_camera_embedding(
                target_c2ws=relative,
                target_Ks=intrinsics,
                image_height=height,
                image_width=width,
                patches_y=height // pipe.height_division_factor,
                patches_x=width // pipe.width_division_factor,
                device=pipe.device,
                camera_sample_strategy=camera_sample_strategy,
                drop_camera=False,
            ).to(device=pipe.device, dtype=pipe.torch_dtype)

        camera_embedding = camera_features(target_c2ws, target_Ks)
        source_camera_embedding = camera_features(input_c2ws, input_Ks)
        target_frames = latents.shape[2]

        def encode(video):
            if video.shape[1] != 3 and video.shape[2] == 3:
                video = video.permute(0, 2, 1, 3, 4)
            return pipe.vae.encode(video.to(pipe.torch_dtype), device=pipe.device)

        source = encode(context_frames)
        if padding_type == "repeat" and source.shape[2] == 1:
            y = source.repeat(1, 1, target_frames, 1, 1)
        else:
            y = source.new_zeros(
                source.shape[0], source.shape[1], target_frames, *source.shape[3:]
            )
            y[:, :, : source.shape[2]] = source
        warped_latents = encode(warped_video)
        warp_y_mask = torch.ones_like(warped_latents[:, :1])
        packing = dict(
            target_f_latent=target_frames,
            height=height,
            width=width,
            device=pipe.device,
            dtype=pipe.torch_dtype,
        )
        warp_mask = pack_frame_concat_mask(occ_mask, **packing)
        warp_coords = pack_frame_concat_condition(warp_coord_video, **packing)
        source_mask_latents = pack_frame_concat_mask(source_mask, **packing)
        source_coords = pack_frame_concat_condition(source_coord_video, **packing)
        return dict(
            y=y,
            source_mask_latents=source_mask_latents,
            source_coord_latents=source_coords,
            warped_latents=warped_latents,
            warp_y_mask_latents=warp_y_mask,
            warp_mask_latents=warp_mask,
            warp_coord_latents=warp_coords,
            camera_embedding=camera_embedding,
            source_camera_embedding=source_camera_embedding,
        )


def build_i2v_warp_y_condition(warped_latents: torch.Tensor, target_f_latent: int, warp_dropout: bool=False, mask_channels: int=4, occ_mask_latents: Optional[torch.Tensor]=None):
    """Build the I2V warp-as-y conditioning ``[mask(4) | warp(16)]`` (20-ch).

    Aligns the warp latents to ``target_f_latent`` (pad last frame / truncate), optionally
    zeroes both warp and mask for warp dropout, and prepends an I2V mask. The caller decides whether to
    channel-concat the (per-step) noisy latent in front of this tail:
      - ``use_i2v_warp_y_condition``: ``y = [mask | warp]`` (noisy concatenated later)
      - ``i2v_warp_y_concat_source``:        ``target = [noisy | mask | warp]``
    Keeping this single source of truth guarantees both paths build an identical composite.

    Mask channels default to all-ones ("all warp valid"). If ``occ_mask_latents`` is given
    (occlusion/validity mask, 1=valid, 0=disocclusion; produced by the same warp pass so it
    is aligned with ``warped_latents``), it is broadcast across the mask channels instead, so
    the model is told which warp pixels are trustworthy (reduces copying warp errors).
    """
    if warped_latents is None:
        raise ValueError('build_i2v_warp_y_condition requires warped_latents (RGB warp).')

    def _align_t(t):
        if t.shape[2] == target_f_latent:
            return t
        if t.shape[2] < target_f_latent:
            pad_len = target_f_latent - t.shape[2]
            return torch.cat([t, t[:, :, -1:].repeat(1, 1, pad_len, 1, 1)], dim=2)
        return t[:, :, :target_f_latent]
    warped_latents = _align_t(warped_latents)
    if warp_dropout:
        warped_latents = torch.zeros_like(warped_latents)
    if warp_dropout:
        i2v_warp_y_mask = torch.zeros(warped_latents.shape[0], mask_channels, target_f_latent, warped_latents.shape[-2], warped_latents.shape[-1], device=warped_latents.device, dtype=warped_latents.dtype)
    elif occ_mask_latents is not None:
        occ = _align_t(occ_mask_latents).to(device=warped_latents.device, dtype=warped_latents.dtype)
        if occ.shape[1] != 1:
            occ = occ[:, :1]
        i2v_warp_y_mask = occ.clamp(0, 1).expand(-1, mask_channels, -1, -1, -1).contiguous()
    else:
        i2v_warp_y_mask = torch.ones(warped_latents.shape[0], mask_channels, target_f_latent, warped_latents.shape[-2], warped_latents.shape[-1], device=warped_latents.device, dtype=warped_latents.dtype)
    return torch.cat([i2v_warp_y_mask, warped_latents], dim=1)

def predict_noise(dit: WanModel, latents: torch.Tensor=None, timestep: torch.Tensor=None, context: torch.Tensor=None, clip_feature: Optional[torch.Tensor]=None, y: Optional[torch.Tensor]=None, source_mask_latents=None, source_coord_latents=None, warped_latents=None, warp_y_mask_latents=None, warp_rgb_mask_latents=None, warp_mask_latents=None, warp_coord_latents=None, frame_concat_warp_drop_mask=None, frame_concat_source_drop_mask=None, camera_embedding=None, source_camera_embedding=None, warp_dropout: bool=False, frame_concat_stage_switch_ratio: float=0.85, num_train_timesteps: int=1000, **kwargs):
    t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
    t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
    context = dit.text_embedding(context)
    x = latents
    if x.shape[0] != context.shape[0]:
        x = torch.concat([x] * context.shape[0], dim=0)
    if timestep.shape[0] != context.shape[0]:
        timestep = torch.concat([timestep] * context.shape[0], dim=0)
    frame_concat_encoder = getattr(dit, 'frame_concat_latent_encoder', None)
    effective_warp_drop_mask = None
    effective_source_drop_mask = None
    hard_warp_dropout = warp_dropout

    def _uses_standalone_coord_qk(coord_latents):
        return coord_latents is not None
    standalone_warp_coord_qk_latents = warp_coord_latents
    standalone_warp_coord_qk_mask_latents = warp_mask_latents
    i2v_warp_y_concat_source = True
    stage_conditioning = apply_frame_concat_stage_conditioning(source_latents=y, source_mask_latents=source_mask_latents, source_coord_latents=source_coord_latents, warped_latents=warped_latents, warp_mask_latents=warp_mask_latents, warp_coord_latents=warp_coord_latents, timestep=timestep, num_train_timesteps=num_train_timesteps, enabled=False, switch_timestep_ratio=frame_concat_stage_switch_ratio)
    y = stage_conditioning.source_latents
    source_mask_latents = stage_conditioning.source_mask_latents
    source_coord_latents = stage_conditioning.source_coord_latents
    warped_latents = stage_conditioning.warped_latents
    if y is not None:
        effective_source_drop_mask = frame_concat_encoder.build_source_null_mask(source_mask_latents, effective_source_drop_mask)
    if warped_latents is None:
        warp_rgb_mask_latents = None
    warp_mask_latents = stage_conditioning.warp_mask_latents
    warp_coord_latents = stage_conditioning.warp_coord_latents
    active_uses_standalone_warp_coord_qk = _uses_standalone_coord_qk(standalone_warp_coord_qk_latents)
    active_uses_standalone_source_coord_qk = _uses_standalone_coord_qk(source_coord_latents)
    context = prepare_condition_context_inputs(dit=dit, context=context, clip_feature=clip_feature)
    frame_concat_target_grid_size = None
    frame_concat_target_token_count = None
    frame_concat_num_segments = 1
    coord_qk_bias = None
    if i2v_warp_y_concat_source:
        if warped_latents is None:
            raise ValueError('i2v_warp_y_concat_source requires an RGB warped_video condition (warped_latents).')
        warp_y_mask_embedding_latents = None
        _warp_y_occ = warp_y_mask_latents
        warp_y_condition = build_i2v_warp_y_condition(warped_latents, x.shape[2], warp_dropout=hard_warp_dropout, occ_mask_latents=_warp_y_occ)
        x = torch.cat([x, warp_y_condition], dim=1)
        warped_latents = None
        warp_rgb_mask_latents = None
        warp_mask_latents = None
        warp_coord_latents = None
    else:
        warp_y_mask_embedding_latents = None
    (x, frame_concat_target_grid_size, frame_concat_target_token_count, frame_concat_num_segments, coord_qk_bias) = dit.frame_concat_patchify(target_latents=x, source_latents=y, source_coord_latents=None if active_uses_standalone_source_coord_qk else source_coord_latents, source_mask_latents=source_mask_latents, warped_latents=None if hard_warp_dropout else warped_latents, warp_mask_latents=warp_rgb_mask_latents if warped_latents is not None else warp_mask_latents, occ_mask_latents=warp_y_mask_embedding_latents, warp_coord_latents=None if active_uses_standalone_warp_coord_qk else None if hard_warp_dropout else warp_coord_latents, warp_as_target_condition=False, return_qk_bias=True, warp_drop_mask=effective_warp_drop_mask, source_drop_mask=effective_source_drop_mask)

    def _add_frame_concat_segment_qk_bias(qk_bias, segment_bias, segment_index):
        segment_f = int(segment_bias.shape[2])
        if segment_bias.shape[-2:] != qk_bias.shape[-2:]:
            raise ValueError(f'Coordinate Q/K grid {tuple(segment_bias.shape[-2:])} does not match frame-concat grid {tuple(qk_bias.shape[-2:])}')
        start = int(segment_index) * segment_f
        qk_bias[:, :, start:start + segment_f] = qk_bias[:, :, start:start + segment_f] + segment_bias
        return qk_bias
    if active_uses_standalone_warp_coord_qk and (not hard_warp_dropout):
        frame_concat_warp_coord_qk_bias = dit.coord_qk_encode(standalone_warp_coord_qk_latents, standalone_warp_coord_qk_mask_latents)
        frame_concat_warp_coord_qk_bias = frame_concat_encoder.mask_dropped_buffer_tokens(frame_concat_warp_coord_qk_bias, effective_warp_drop_mask)
        if coord_qk_bias is None:
            coord_qk_bias = x.new_zeros((x.shape[0], dit.coord_qk_channels()) + tuple(x.shape[2:]))
        coord_qk_bias = _add_frame_concat_segment_qk_bias(coord_qk_bias, frame_concat_warp_coord_qk_bias, segment_index=0)
    if active_uses_standalone_source_coord_qk and y is not None:
        frame_concat_source_coord_qk_bias = dit.coord_qk_encode(source_coord_latents, source_mask_latents)
        frame_concat_source_coord_qk_bias = frame_concat_encoder.mask_dropped_buffer_tokens(frame_concat_source_coord_qk_bias, effective_source_drop_mask)
        if coord_qk_bias is None:
            coord_qk_bias = x.new_zeros((x.shape[0], dit.coord_qk_channels()) + tuple(x.shape[2:]))
        source_segment_index = frame_concat_num_segments - 1
        coord_qk_bias = _add_frame_concat_segment_qk_bias(coord_qk_bias, frame_concat_source_coord_qk_bias, segment_index=source_segment_index)
    (f, h, w) = x.shape[2:]
    x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
    if coord_qk_bias is not None:
        coord_qk_bias = rearrange(coord_qk_bias, 'b c f h w -> b (f h w) c').contiguous()
    if camera_embedding is not None:
        if source_camera_embedding is not None:
            seg_embs = [camera_embedding] * (frame_concat_num_segments - 1) + [source_camera_embedding]
            for seg in seg_embs:
                if seg.shape[1:] != camera_embedding.shape[1:]:
                    raise ValueError(f'Per-segment camera embeddings must share [F,h,w,D]; got {tuple(seg.shape)} vs {tuple(camera_embedding.shape)}')
            camera_embedding = rearrange(torch.cat(seg_embs, dim=1), 'b f h w d -> b (f h w) d').contiguous()
            expected_tokens = frame_concat_target_token_count * frame_concat_num_segments
            if camera_embedding.shape[1] != expected_tokens:
                raise ValueError(f'Per-segment camera tokens {camera_embedding.shape[1]} do not match target tokens * segments ({expected_tokens})')
        else:
            camera_embedding = rearrange(camera_embedding, 'b f h w d -> b (f h w) d').contiguous()
            if camera_embedding.shape[1] != frame_concat_target_token_count:
                raise ValueError(f'Camera tokens {camera_embedding.shape[1]} do not match target tokens {frame_concat_target_token_count}')
            camera_embedding = torch.cat([camera_embedding] * frame_concat_num_segments, dim=1)
    freqs = build_frame_concat_freqs(dit, target_grid_size=frame_concat_target_grid_size, num_segments=frame_concat_num_segments, device=x.device, interleaved_tokens=False)
    for block in dit.blocks:
        x = block(x, context, t_mod, freqs, camera_embedding=camera_embedding, qk_bias=coord_qk_bias)
    x = dit.head(x, t)
    x = x[:, :frame_concat_target_token_count]
    (target_f, target_h, target_w) = frame_concat_target_grid_size
    x = dit.unpatchify(x, (target_f, target_h, target_w))
    return x

def enable_rover_vram_management(self, num_persistent_param_in_dit=None, vram_limit=None, vram_buffer=0.5):
    self.vram_management_enabled = True
    if num_persistent_param_in_dit is not None:
        vram_limit = None
    else:
        if vram_limit is None:
            vram_limit = self.get_vram()
        vram_limit = vram_limit - vram_buffer
    if self.text_encoder is not None:
        dtype = next(iter(self.text_encoder.parameters())).dtype
        enable_vram_management(self.text_encoder, module_map={torch.nn.Linear: AutoWrappedLinear, torch.nn.Embedding: AutoWrappedModule, T5RelativeEmbedding: AutoWrappedModule, T5LayerNorm: AutoWrappedModule}, module_config=dict(offload_dtype=dtype, offload_device='cpu', onload_dtype=dtype, onload_device='cpu', computation_dtype=self.torch_dtype, computation_device=self.device), vram_limit=vram_limit)
    if self.dit is not None:
        dtype = next(iter(self.dit.parameters())).dtype
        device = 'cpu' if vram_limit is not None else self.device
        enable_vram_management(self.dit, module_map={torch.nn.Linear: AutoWrappedLinear, torch.nn.Conv3d: AutoWrappedModule, torch.nn.LayerNorm: WanAutoCastLayerNorm, RMSNorm: AutoWrappedModule, torch.nn.Conv2d: AutoWrappedModule, torch.nn.Conv1d: AutoWrappedModule, torch.nn.Embedding: AutoWrappedModule}, module_config=dict(offload_dtype=dtype, offload_device='cpu', onload_dtype=dtype, onload_device=device, computation_dtype=self.torch_dtype, computation_device=self.device), max_num_param=num_persistent_param_in_dit, overflow_module_config=dict(offload_dtype=dtype, offload_device='cpu', onload_dtype=dtype, onload_device='cpu', computation_dtype=self.torch_dtype, computation_device=self.device), vram_limit=vram_limit)
    if self.vae is not None:
        dtype = next(iter(self.vae.parameters())).dtype
        enable_vram_management(self.vae, module_map={torch.nn.Linear: AutoWrappedLinear, torch.nn.Conv2d: AutoWrappedModule, RMS_norm: AutoWrappedModule, CausalConv3d: AutoWrappedModule, Upsample: AutoWrappedModule, torch.nn.SiLU: AutoWrappedModule, torch.nn.Dropout: AutoWrappedModule}, module_config=dict(offload_dtype=dtype, offload_device='cpu', onload_dtype=dtype, onload_device=self.device, computation_dtype=self.torch_dtype, computation_device=self.device))
    if self.image_encoder is not None:
        dtype = next(iter(self.image_encoder.parameters())).dtype
        enable_vram_management(self.image_encoder, module_map={torch.nn.Linear: AutoWrappedLinear, torch.nn.Conv2d: AutoWrappedModule, torch.nn.LayerNorm: AutoWrappedModule}, module_config=dict(offload_dtype=dtype, offload_device='cpu', onload_dtype=dtype, onload_device='cpu', computation_dtype=dtype, computation_device=self.device))
