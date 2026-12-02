# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI plumbing with real CPU input preparation and MP4 output.

Only the GPU hardware boundary and pretrained generation are substituted. This
test does not establish pretrained model or NVIDIA GPU inference correctness.
"""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import imageio.v2 as imageio
import numpy as np

import infer
from rover.inputs import prepare_conditioning


class InferenceCLIContractTest(unittest.TestCase):
    def test_nondefault_npz_dimensions_and_padded_sequences_reach_manifest(self):
        n, height, width = 17, 32, 48
        rgb = np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None],
                              (n, height, width, 3)).copy()
        intrinsics = np.array([[32.0, 0.0, 24.0], [0.0, 32.0, 16.0],
                               [0.0, 0.0, 1.0]], dtype=np.float32)
        data = dict(
            rgb=rgb, depth=np.ones((n, height, width), dtype=np.float32),
            source_w2c=np.repeat(np.eye(4, dtype=np.float32)[None], n, axis=0),
            target_c2w=np.repeat(np.eye(4, dtype=np.float32)[None], n, axis=0),
            source_K=np.repeat(intrinsics[None], n, axis=0),
            target_K=np.repeat(intrinsics[None], n, axis=0),
        )
        generated = np.random.default_rng(4).integers(
            0, 256, size=(49, height, width, 3), dtype=np.uint8)
        pipeline = Mock(return_value=generated)
        pipeline.checkpoint_report = {"missing_frozen_base_keys": [], "loaded_keys": 1}
        conditions_seen = []

        def prepare_on_cpu(inputs):
            conditions = prepare_conditioning(inputs, device="cpu")
            conditions_seen.append(conditions)
            return conditions

        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.npz"
            output_path = Path(directory) / "results"
            np.savez(input_path, **data)
            argv = ["infer.py", "--base-model", str(Path(directory) / "base"),
                    "--checkpoint", str(Path(directory) / "rover.safetensors"),
                    "--input", str(input_path), "--output", str(output_path),
                    "--steps", "2", "--fps", "12", "--seed", "9"]
            with patch("sys.argv", argv), \
                    patch.object(infer.torch.cuda, "is_available", return_value=True), \
                    patch.object(infer.torch.cuda, "synchronize"), \
                    patch.object(infer.torch.cuda, "get_device_name", return_value="CLI test"), \
                    patch.object(infer.RoverPipeline, "from_pretrained", return_value=pipeline), \
                    patch.object(infer, "prepare_conditioning", side_effect=prepare_on_cpu), \
                    redirect_stdout(io.StringIO()):
                infer.main()

            pipeline.assert_called_once()
            self.assertEqual(len(conditions_seen), 1)
            kwargs = pipeline.call_args.kwargs
            self.assertEqual((kwargs["height"], kwargs["width"]), (height, width))
            self.assertEqual(kwargs["context_frames"].shape, (1, 49, 3, height, width))
            self.assertIs(kwargs["warped_video"], conditions_seen[0]["warped_video"])
            self.assertEqual((kwargs["seed"], kwargs["num_inference_steps"]), (9, 2))

            manifest = json.loads((output_path / "manifest.json").read_text())
            self.assertEqual(manifest["settings"]["height"], height)
            self.assertEqual(manifest["settings"]["width"], width)
            self.assertEqual(manifest["frame_count"], 49)
            self.assertEqual(manifest["input_frame_count"], n)
            indices = np.minimum(np.arange(49), n - 1)
            self.assertEqual(manifest["source_indices"], indices.tolist())
            self.assertEqual(manifest["generated_rgb_sha256"],
                             hashlib.sha256(generated.tobytes()).hexdigest())
            self.assertEqual(manifest["comparison_order"], ["input", "warp", "gen"])

            warp = ((conditions_seen[0]["warped_video"][0].float().cpu()
                     .permute(0, 2, 3, 1).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
            expected = {"input": rgb[indices], "warp": warp, "gen": generated,
                        "comparison": np.concatenate([rgb[indices], warp, generated], axis=1)}
            self.assertEqual(set(manifest["videos"]), set(expected))
            self.assertEqual(sorted(path.name for path in output_path.iterdir()),
                             sorted([f"{name}.mp4" for name in expected] + ["manifest.json"]))
            for name, frames in expected.items():
                with self.subTest(video=name):
                    metadata = manifest["videos"][name]
                    self.assertEqual((metadata["frames"], metadata["fps"]), (49, 12))
                    self.assertEqual(metadata["size"], [frames.shape[2], frames.shape[1]])
                    with imageio.get_reader(output_path / f"{name}.mp4") as reader:
                        decoded = np.stack([np.asarray(frame) for frame in reader])
                    self.assertEqual(decoded.shape, frames.shape)
            # Input frames are flat per-frame colors, so lossy H.264 must stay close.
            with imageio.get_reader(output_path / "input.mp4") as reader:
                decoded_input = np.stack([np.asarray(frame) for frame in reader])
            self.assertLess(np.abs(decoded_input.astype(np.int16) - rgb[indices]).mean(), 3.0)


if __name__ == "__main__":
    unittest.main()
