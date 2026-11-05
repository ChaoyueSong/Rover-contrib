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

"""Single-window Rover inference."""
from pathlib import Path
import re

import torch
from safetensors.torch import load_file
from tqdm import tqdm

from ..models import ModelManager
from ..prompters import WanPrompter
from ..schedulers.flow_match import FlowMatchScheduler
from ..utils import BasePipeline, PipelineUnitRunner


class RoverPipeline(BasePipeline):
    def __init__(self, device="cuda", torch_dtype=torch.bfloat16):
        super().__init__(device=device, torch_dtype=torch_dtype, height_division_factor=16,
                         width_division_factor=16, time_division_factor=4, time_division_remainder=1)
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.prompter = WanPrompter()
        self.text_encoder = self.image_encoder = self.dit = self.vae = None
        self.model_names = ["text_encoder", "dit", "vae", "image_encoder"]
        self.unit_runner = PipelineUnitRunner()

    @classmethod
    def from_pretrained(cls, base_model, checkpoint, tokenizer=None, device="cuda", torch_dtype=torch.bfloat16):
        from .rover_units import enable_rover_vram_management
        base_model = Path(base_model)
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        # Do not load both a merged file and its original shards.
        merged = base_model / "diffusion_pytorch_model.safetensors"
        shards = sorted(base_model.glob("diffusion_pytorch_model-*-of-*.safetensors"))
        dit_files = str(merged) if merged.is_file() else [str(p) for p in shards]
        if not dit_files:
            raise FileNotFoundError("Missing Wan2.1-I2V-14B-480P DiT weights")
        auxiliary = [base_model / "models_t5_umt5-xxl-enc-bf16.pth",
                     base_model / "Wan2.1_VAE.pth",
                     base_model / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"]
        for path in auxiliary:
            if not path.is_file():
                raise FileNotFoundError(path)
        pipe = cls(device=device, torch_dtype=torch_dtype)
        manager = ModelManager(device=device, torch_dtype=torch_dtype)
        manager.load_model(dit_files, device=device, torch_dtype=torch_dtype)
        for path in auxiliary:
            manager.load_model(str(path), device="cpu", torch_dtype=torch_dtype)
        pipe.text_encoder = manager.fetch_model("wan_video_text_encoder")
        pipe.dit = manager.fetch_model("wan_video_dit")
        pipe.vae = manager.fetch_model("wan_video_vae")
        pipe.image_encoder = manager.fetch_model("wan_video_image_encoder")
        pipe.prompter.fetch_models(pipe.text_encoder)
        pipe.prompter.fetch_tokenizer(str(tokenizer or base_model / "google/umt5-xxl"))
        pipe.dit.set_frame_concat_mode(
            enable=True, mask_in_channels=4 * pipe.vae.upsampling_factor**2,
            warp_coord_in_channels=0, source_coord_in_channels=0,
            source_embedding_channels=16, interleaved_tokens=False,
            coord_qk_injection=True, enable_warp_rgb_embedding=False,
            i2v_warp_y_concat_source=True, i2v_warp_y_use_occ_mask=False,
            frame_concat_warp_y_mask_embedding=False, warp_dropout_use_learned_null=False,
            source_dropout_use_learned_null=False, source_mask_use_learned_null=False,
            device=device, dtype=torch_dtype,
        )
        pipe.dit.i2v_warp_y_use_occ_mask = False
        pipe.dit.set_coord_qk_conditioning(
            enable=True, coord_in_channels=3 * 4 * pipe.vae.upsampling_factor**2,
            device=device, dtype=torch_dtype, use_mask=True, per_block=False, zero_init=False,
        )
        pipe.dit.set_camera_conditioning(
            enable=True, device=device, dtype=torch_dtype, camera_qk_injection=True,
            cam_in_dim=6,
        )
        pipe.dit.frame_concat_per_segment_camera = True
        pipe.dit.frame_concat_relative_camera = True
        pipe.load_checkpoint(checkpoint)
        del manager
        pipe.dit.eval()
        enable_rover_vram_management(pipe)
        return pipe

    def load_checkpoint(self, checkpoint):
        weights = load_file(str(checkpoint), device="cpu")
        # Normalize an optional namespace on the shared coordinate encoder.
        for key in list(weights):
            module, _, parameter = key.rpartition(".")
            if "." not in module and module.endswith("_coord_qk_encoder"):
                canonical = f"coord_qk_encoder.{parameter}"
                if canonical in weights:
                    raise ValueError(f"Duplicate checkpoint parameter: {canonical}")
                weights[canonical] = weights.pop(key)
        missing, unexpected = self.dit.load_state_dict(weights, strict=False)
        # Frozen base parameters may be omitted from a training checkpoint. Record
        # the exact list instead of silently accepting a different architecture.
        frozen = re.compile(
            r"(?:patch_embedding|text_embedding|time_embedding|time_projection|head|img_emb)\."
            r"|blocks\.\d+\.(?:modulation$|cross_attn\.|norm3\.|ffn\.)"
            r"|frame_concat_latent_encoder\.(?:target|source)_patch_embedding\."
        )
        bad_missing = [key for key in missing if not frozen.match(key)]
        if unexpected or bad_missing:
            raise ValueError(f"Incompatible Rover checkpoint: missing={bad_missing}, unexpected={unexpected}")
        self.checkpoint_report = {"missing_frozen_base_keys": missing, "loaded_keys": len(weights)}

    @torch.no_grad()
    def __call__(self, *, context_frames, input_c2ws, target_c2ws, input_Ks, target_Ks,
                 warped_video, occ_mask, source_coord_video, warp_coord_video,
                 source_mask=None, rgb_occ_mask=None, extra_reference_images=None,
                 input_depths=None, prompt="", negative_prompt="",
                 seed=1, height=480, width=832, num_frames=49, num_inference_steps=50,
                 source_cfg_scale=1.0, warp_cfg_scale=1.0, cfg_scale=1.0,
                 tiled=True, tile_size=(30, 52), tile_stride=(15, 26), progress_bar_cmd=tqdm):
        from .rover_units import (
            ShapeChecker, NoiseInitializer,
            PromptEmbedder,
            CLIPImageEmbedder, MultiViewConditioner, predict_noise,
        )
        if num_frames != 49:
            raise ValueError("This release supports exactly one 49-frame window.")
        if min(source_cfg_scale, warp_cfg_scale, cfg_scale) < 1:
            raise ValueError("CFG scales must be >= 1; no guidance means all scales are 1.")
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=1.0, shift=5.0)
        shared = dict(
            context_frames=context_frames, input_c2ws=input_c2ws, target_c2ws=target_c2ws,
            input_Ks=input_Ks, target_Ks=target_Ks, warped_video=warped_video,
            occ_mask=occ_mask, source_coord_video=source_coord_video, warp_coord_video=warp_coord_video,
            source_mask=source_mask, rgb_occ_mask=rgb_occ_mask,
            input_depths=input_depths, seed=seed, height=height, width=width, num_frames=num_frames,
            cfg_scale=cfg_scale, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride,
        )
        shared.update(reference_images=extra_reference_images, rand_device="cpu", padding_type="zero",
                      video_input=True, camera_sample_strategy="first", cfg_merge=False,
                      sv_anchor_frame_idx=0)
        positive, negative = {"prompt": prompt, "positive": True}, {"negative_prompt": negative_prompt, "positive": False}
        units = [ShapeChecker(), NoiseInitializer(),
                 PromptEmbedder(),
                 CLIPImageEmbedder(), MultiViewConditioner()]
        for unit in units:
            shared, positive, negative = self.unit_runner(unit, self, shared, positive, negative)
            if isinstance(unit, NoiseInitializer):
                shared["latents"] = shared["noise"]
        source_unconditional = {}
        if source_cfg_scale != 1.0:
            source_seed = None if seed is None else int(seed) + 2000003
            for offset, key in enumerate(("y", "source_coord_latents")):
                value = shared.get(key)
                if value is not None:
                    source_unconditional[key] = self.generate_noise(
                        value.shape,
                        seed=None if source_seed is None else source_seed + offset,
                        rand_device="cpu",
                        device=value.device,
                        torch_dtype=value.dtype,
                    )
            mask = shared.get("source_mask_latents")
            source_unconditional["source_mask_latents"] = (
                torch.zeros_like(mask) if mask is not None else None
            )
        warp_unconditional = {}
        if warp_cfg_scale != 1.0:
            warp_seed = None if seed is None else int(seed) + 3000001
            for offset, key in enumerate(("warped_latents", "warp_coord_latents")):
                value = shared.get(key)
                if value is not None:
                    warp_unconditional[key] = self.generate_noise(
                        value.shape,
                        seed=None if warp_seed is None else warp_seed + offset,
                        rand_device="cpu",
                        device=value.device,
                        torch_dtype=value.dtype,
                    )
            for key in ("warp_y_mask_latents", "warp_mask_latents", "warp_rgb_mask_latents"):
                mask = shared.get(key)
                warp_unconditional[key] = torch.zeros_like(mask) if mask is not None else None
        self.load_models_to_device(["dit"])
        for step, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            t = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)

            def predict(drop_source=False, drop_warp=False):
                inputs = dict(shared)
                if drop_source:
                    inputs.update(source_unconditional)
                if drop_warp:
                    inputs.update(warp_unconditional)
                full = predict_noise(dit=self.dit, **inputs, **positive, timestep=t)
                if cfg_scale != 1.0:
                    uncond = predict_noise(dit=self.dit, **inputs, **negative, timestep=t)
                    return uncond + cfg_scale * (full - uncond)
                return full

            full = predict()
            velocity = full
            if warp_cfg_scale != 1.0:
                velocity = velocity + (warp_cfg_scale - 1.0) * (full - predict(drop_warp=True))
            if source_cfg_scale != 1.0:
                velocity = velocity + (source_cfg_scale - 1.0) * (full - predict(drop_source=True))
            shared["latents"] = self.scheduler.step(velocity, timestep, shared["latents"])
        self.load_models_to_device(["vae"])
        video = self.vae.decode(shared["latents"], device=self.device, tiled=tiled,
                                tile_size=tile_size, tile_stride=tile_stride)
        video = self.vae_output_to_video(video)
        self.load_models_to_device([])
        return video
