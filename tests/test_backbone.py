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

"""Real CPU denoiser/checkpoint contracts with synthetic data and tiny widths.

These tests do not load pretrained weights, the full text/image encoders, or a
GPU. They exercise Rover's frame-concat, coordinate, and camera paths directly.
"""
from pathlib import Path
import tempfile
import unittest

from safetensors.torch import save_file
import torch

from rover.conditioning.camera import prepare_camera_embedding
from rover.models.wan_video_dit import WanModel
from rover.pipelines.rover import RoverPipeline
from rover.pipelines.rover_units import predict_noise


class BackboneContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    @staticmethod
    def model(seed=0):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = WanModel(
                dim=24, in_dim=36, ffn_dim=48, out_dim=16, text_dim=8,
                freq_dim=12, eps=1e-5, patch_size=(1, 2, 2), num_heads=2,
                num_layers=1, has_image_input=False, require_clip_embedding=False,
            )
            model.set_frame_concat_mode(
                mask_in_channels=4, source_embedding_channels=16,
                coord_qk_injection=True, enable_warp_rgb_embedding=False,
                i2v_warp_y_concat_source=True,
            )
            model.set_coord_qk_conditioning(
                coord_in_channels=12, use_mask=True, zero_init=False,
            )
            model.set_camera_conditioning(camera_qk_injection=True)
        return model.eval()

    @staticmethod
    def inputs():
        generator = torch.Generator().manual_seed(7)
        rand = lambda *shape: torch.randn(*shape, generator=generator)
        return dict(
            latents=rand(1, 16, 2, 4, 4), timestep=torch.tensor([500.0]),
            context=rand(1, 3, 8), y=rand(1, 16, 2, 4, 4),
            warped_latents=rand(1, 16, 2, 4, 4),
            source_mask_latents=torch.ones(1, 4, 2, 4, 4),
            warp_mask_latents=torch.ones(1, 4, 2, 4, 4),
            source_coord_latents=rand(1, 12, 2, 4, 4),
            warp_coord_latents=rand(1, 12, 2, 4, 4),
            camera_embedding=rand(1, 2, 2, 2, 6),
            source_camera_embedding=rand(1, 2, 2, 2, 6),
        )

    @staticmethod
    def predict(model, inputs):
        with torch.inference_mode():
            return predict_noise(model, **inputs)

    def assert_changed(self, actual, expected):
        self.assertGreater((actual - expected).abs().max().item(), 1e-5)

    def test_prediction_is_finite_deterministic_and_uses_source_and_warp(self):
        model, inputs = self.model(), self.inputs()
        expected = self.predict(model, inputs)
        self.assertEqual(expected.shape, inputs["latents"].shape)
        self.assertTrue(expected.isfinite().all().item())
        torch.testing.assert_close(self.predict(model, inputs), expected, rtol=0, atol=0)
        for key in ("y", "warped_latents"):
            with self.subTest(condition=key):
                changed = dict(inputs, **{key: inputs[key] + 2})
                self.assert_changed(self.predict(model, changed), expected)
        with self.assertRaisesRegex(ValueError, "requires an RGB warped_video"):
            self.predict(model, dict(inputs, warped_latents=None))

    def test_invalid_coordinates_cannot_change_prediction(self):
        model, inputs = self.model(), self.inputs()
        inputs.update(source_mask_latents=torch.zeros_like(inputs["source_mask_latents"]),
                      warp_mask_latents=torch.zeros_like(inputs["warp_mask_latents"]))
        expected = self.predict(model, inputs)
        changed = dict(inputs,
                       source_coord_latents=inputs["source_coord_latents"] + 0.25,
                       warp_coord_latents=inputs["warp_coord_latents"] + 0.25)
        torch.testing.assert_close(self.predict(model, changed), expected, rtol=0, atol=0)
        valid = dict(inputs, source_mask_latents=torch.ones_like(inputs["source_mask_latents"]),
                     warp_mask_latents=torch.ones_like(inputs["warp_mask_latents"]))
        valid_changed = dict(valid, source_coord_latents=changed["source_coord_latents"],
                             warp_coord_latents=changed["warp_coord_latents"])
        self.assert_changed(self.predict(model, valid_changed), self.predict(model, valid))

    def test_camera_paths_are_neutral_until_trained_then_affect_prediction(self):
        model, inputs = self.model(), self.inputs()
        changed = dict(inputs, source_camera_embedding=inputs["source_camera_embedding"] + 2)
        torch.testing.assert_close(self.predict(model, changed), self.predict(model, inputs),
                                   rtol=0, atol=0)
        with torch.no_grad():
            generator = torch.Generator().manual_seed(12)
            model.blocks[0].cam_encoder.weight.copy_(
                torch.randn(24, 6, generator=generator) * 0.1)
        self.assert_changed(self.predict(model, changed), self.predict(model, inputs))
        with self.assertRaisesRegex(ValueError, "Per-segment camera embeddings must share"):
            self.predict(model, dict(inputs, source_camera_embedding=torch.zeros(1, 1, 2, 2, 6)))
        with self.assertRaisesRegex(ValueError, "Camera tokens .* do not match"):
            self.predict(model, dict(inputs, source_camera_embedding=None,
                                     camera_embedding=torch.zeros(1, 1, 2, 2, 6)))

    def test_camera_preparation_samples_frame_zero_then_each_four_frames(self):
        c2ws = [torch.eye(4).unsqueeze(0) for _ in range(5)]
        for index, camera in enumerate(c2ws):
            camera[:, 0, 3] = index
        intrinsics = [torch.tensor([[8.0, 8.0, 4.0, 4.0]]) for _ in c2ws]
        kwargs = dict(target_c2ws=c2ws, target_Ks=intrinsics,
                      image_height=8, image_width=8, patches_y=2, patches_x=2,
                      device=torch.device("cpu"))
        embedding = prepare_camera_embedding(**kwargs)
        self.assertEqual(embedding.shape, (1, 2, 2, 2, 6))
        torch.testing.assert_close(embedding[..., 3:].norm(dim=-1),
                                   torch.ones(1, 2, 2, 2))
        torch.testing.assert_close(embedding[:, 0, ..., :3], torch.zeros(1, 2, 2, 3))
        # Default sampling retains frames 0 and 1; the second camera moved by 1.
        expected_moment = torch.linalg.cross(
            torch.tensor([1.0, 0.0, 0.0]).expand(1, 2, 2, 3),
            embedding[:, 1, ..., 3:],
        )
        torch.testing.assert_close(embedding[:, 1, ..., :3], expected_moment)
        torch.testing.assert_close(prepare_camera_embedding(**kwargs, drop_camera=True),
                                   torch.zeros_like(embedding), rtol=0, atol=0)

    def test_safetensors_checkpoint_roundtrip_preserves_prediction(self):
        model, inputs = self.model(), self.inputs()
        pipe = RoverPipeline(device="cpu", torch_dtype=torch.float32)
        pipe.dit = self.model(seed=99)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "tiny.safetensors"
            state = model.state_dict()
            save_file(state, checkpoint)
            pipe.load_checkpoint(checkpoint)
            self.assertEqual(pipe.checkpoint_report["missing_frozen_base_keys"], [])
            self.assertEqual(pipe.checkpoint_report["loaded_keys"], len(state))
            torch.testing.assert_close(self.predict(pipe.dit, inputs), self.predict(model, inputs),
                                       rtol=0, atol=0)
            # The production loader accepts the optional coordinate namespace.
            aliased = {key.replace("coord_qk_encoder.", "rover_coord_qk_encoder."): value
                       for key, value in state.items()}
            save_file(aliased, checkpoint)
            pipe.load_checkpoint(checkpoint)
            torch.testing.assert_close(self.predict(pipe.dit, inputs), self.predict(model, inputs),
                                       rtol=0, atol=0)

    def test_checkpoint_rejects_missing_camera_and_unknown_parameters(self):
        pipe = RoverPipeline(device="cpu", torch_dtype=torch.float32)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "incompatible.safetensors"
            for fault in ("missing_camera", "unknown"):
                with self.subTest(fault=fault):
                    pipe.dit = self.model()
                    state = pipe.dit.state_dict()
                    if fault == "missing_camera":
                        del state["blocks.0.cam_encoder.weight"]
                    else:
                        state["unknown_parameter"] = torch.ones(1)
                    save_file(state, checkpoint)
                    with self.assertRaisesRegex(ValueError, "Incompatible Rover checkpoint"):
                        pipe.load_checkpoint(checkpoint)


if __name__ == "__main__":
    unittest.main()
