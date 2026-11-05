# SPDX-License-Identifier: Apache-2.0
# Copyright [2023] [Zhongjie Duan]
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Model registry entries adapted from DiffSynth-Studio (Apache-2.0).
#
# Modified for Rover: retain only the Wan model registry entries required for inference.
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

from ..models.wan_video_dit import WanModel
from ..models.wan_video_text_encoder import WanTextEncoder
from ..models.wan_video_image_encoder import WanImageEncoder
from ..models.wan_video_vae import WanVideoVAE
model_loader_configs = [(None, '9269f8db9040a9d860eaca435be61814', ['wan_video_dit'], [WanModel], 'civitai'), (None, 'aafcfd9672c3a2456dc46e1cb6e52c70', ['wan_video_dit'], [WanModel], 'civitai'), (None, '6bfcfb3b342cb286ce886889d519a77e', ['wan_video_dit'], [WanModel], 'civitai'), (None, '6d6ccde6845b95ad9114ab993d917893', ['wan_video_dit'], [WanModel], 'civitai'), (None, '349723183fc063b2bfc10bb2835cf677', ['wan_video_dit'], [WanModel], 'civitai'), (None, 'efa44cddf936c70abd0ea28b6cbe946c', ['wan_video_dit'], [WanModel], 'civitai'), (None, '3ef3b1f8e1dab83d5b71fd7b617f859f', ['wan_video_dit'], [WanModel], 'civitai'), (None, '70ddad9d3a133785da5ea371aae09504', ['wan_video_dit'], [WanModel], 'civitai'), (None, '26bde73488a92e64cc20b0a7485b9e5b', ['wan_video_dit'], [WanModel], 'civitai'), (None, '1f5ab7703c6fc803fdded85ff040c316', ['wan_video_dit'], [WanModel], 'civitai'), (None, '5b013604280dd715f8457c6ed6d6a626', ['wan_video_dit'], [WanModel], 'civitai'), (None, '2267d489f0ceb9f21836532952852ee5', ['wan_video_dit'], [WanModel], 'civitai'), (None, '5ec04e02b42d2580483ad69f4e76346a', ['wan_video_dit'], [WanModel], 'civitai'), (None, 'cb104773c6c2cb6df4f9529ad5c60d0b', ['wan_video_dit'], [WanModel], 'diffusers'), (None, '9c8818c2cbea55eca56c7b447df170da', ['wan_video_text_encoder'], [WanTextEncoder], 'civitai'), (None, '5941c53e207d62f20f9025686193c40b', ['wan_video_image_encoder'], [WanImageEncoder], 'civitai'), (None, '1378ea763357eea97acdef78e65d6d96', ['wan_video_vae'], [WanVideoVAE], 'civitai'), (None, 'ccc42284ea13e1ad04693284c7a09be6', ['wan_video_vae'], [WanVideoVAE], 'civitai')]
