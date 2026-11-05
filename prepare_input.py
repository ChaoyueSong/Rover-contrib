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

"""Pack 1–49 source video frames and aligned geometry into an input NPZ."""
import argparse
from pathlib import Path
import numpy as np
from rover.inputs import read_tar_inputs

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tar", required=True, help="Source video frames TAR with images/ entries")
parser.add_argument("--depth", required=True)
parser.add_argument("--target-camera", required=True)
parser.add_argument("--height", type=int, default=480)
parser.add_argument("--width", type=int, default=832)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
data = read_tar_inputs(args.tar, args.depth, args.target_camera, args.height, args.width)
if args.output.exists():
    raise FileExistsError(args.output)
args.output.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.output, **data)
print(args.output)
