# SPDX-License-Identifier: Apache-2.0
# Copyright [2023] [Zhongjie Duan]
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Model exports adapted from the DiffSynth-Studio package (Apache-2.0).
#
# Modified for Rover: export only ModelManager and load_state_dict.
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

from .model_manager import ModelManager
from .utils import load_state_dict
