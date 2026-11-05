#!/usr/bin/env python3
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

"""Generate one 49-frame novel-view clip with Rover."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from rover.inputs import pad_inputs, prepare_conditioning, read_tar_inputs, validate_inputs
from rover.output import write_png_sequence
from rover.pipelines.rover import RoverPipeline


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True, help="Wan2.1-I2V-14B-480P directory")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Rover checkpoint")
    parser.add_argument("--tokenizer", type=Path, help="Optional UMT5 tokenizer directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="Prepared RGB/depth/camera NPZ with 1–49 aligned frames")
    group.add_argument("--tar", type=Path, help="Source video frames TAR with 1–49 frames under images/")
    parser.add_argument("--depth", type=Path, help="DA3 NPZ paired with --tar")
    parser.add_argument("--target-camera", type=Path, help="Target camera-to-world NPZ paired with --tar")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--source-cfg", type=float, default=1.5,
                        help="Source guidance scale (default: 1.5); try 1.0 for texture artifacts")
    parser.add_argument("--warp-cfg", type=float, default=1.0)
    args = parser.parse_args()
    if args.tar and (args.depth is None or args.target_camera is None):
        parser.error("--tar requires --depth and --target-camera")
    if args.fps <= 0 or args.steps <= 0:
        parser.error("--fps and --steps must be positive")
    return args


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Rover inference requires an NVIDIA GPU")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty result directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.input:
        with np.load(args.input, allow_pickle=False) as archive:
            data = validate_inputs({k: archive[k] for k in archive.files})
    else:
        data = read_tar_inputs(args.tar, args.depth, args.target_camera, args.height, args.width)
    h, w = data["rgb"].shape[1:3]
    if h % 16 or w % 16:
        raise ValueError("Inference height and width must be multiples of 16")
    input_frame_count = len(data["rgb"])
    data = pad_inputs(data)
    if input_frame_count < 49:
        print(f"Padded {input_frame_count} input frames to 49 by repeating the last RGB/depth/camera entry")
    torch.manual_seed(0)
    pipe = RoverPipeline.from_pretrained(args.base_model, args.checkpoint, args.tokenizer)
    conditions = prepare_conditioning(data)
    started = time.perf_counter()
    output = pipe(**conditions, prompt=args.prompt, seed=args.seed, num_inference_steps=args.steps,
                  source_cfg_scale=args.source_cfg, warp_cfg_scale=args.warp_cfg, cfg_scale=1.0)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    source = data["rgb"]
    warp = ((conditions["warped_video"][0].float().cpu().permute(0, 2, 3, 1).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    generated = np.stack([np.asarray(frame) for frame in output])
    report = {}
    for name, frames in {"input": source, "warp": warp, "gen": generated,
                         "comparison": np.concatenate([source, warp, generated], axis=1)}.items():
        report[name] = write_png_sequence(args.output / name, frames, args.fps)
    if report["comparison"]["size"] != [w, h * 3]:
        raise RuntimeError("Comparison must contain vertically stacked input / warp / gen")
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(height=h, width=w)
    manifest = {
        "model": "Rover", "settings": settings,
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "checkpoint_report": pipe.checkpoint_report, "generation_seconds": elapsed,
        "frame_count": 49, "input_frame_count": input_frame_count,
        "source_indices": [min(i, input_frame_count - 1) for i in range(49)], "frame_sequences": report,
        "generated_rgb_sha256": hashlib.sha256(generated.tobytes()).hexdigest(),
        "comparison_order": ["input", "warp", "gen"],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved 49-frame PNG sequences to {args.output}; playback FPS: {args.fps}")


if __name__ == "__main__":
    main()
