# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lossless inference output without an audio/video codec dependency."""

from pathlib import Path

import numpy as np
from PIL import Image


def write_png_sequence(path: Path, frames: np.ndarray, fps: int) -> dict:
    """Write one 49-frame RGB sequence and describe its playback metadata."""
    path = Path(path)
    frames = np.asarray(frames)
    if fps <= 0:
        raise ValueError("Playback FPS must be positive")
    if (frames.ndim != 4 or frames.shape[0] != 49 or frames.shape[-1] != 3
            or min(frames.shape[1:3]) <= 0 or frames.dtype != np.uint8):
        raise ValueError("Expected 49 uint8 RGB frames shaped [49, H, W, 3]")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Refusing to overwrite a populated frame directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        Image.fromarray(frame).save(path / f"{index:04d}.png", format="PNG")
    return {
        "format": "PNG", "frames": len(frames), "fps": fps,
        "size": [int(frames.shape[2]), int(frames.shape[1])],
        "directory": path.name, "pattern": "%04d.png",
    }
