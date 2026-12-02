# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write Rover's 49-frame results as H.264 MP4 videos."""

from pathlib import Path

import imageio.v2 as imageio
import numpy as np

FRAME_COUNT = 49
DEFAULT_CRF = 18


def write_mp4(path: Path, frames: np.ndarray, fps: int, crf: int = DEFAULT_CRF) -> dict:
    """Encode one 49-frame RGB clip and verify the decoded frame count and FPS.

    Frames must be ``[49, H, W, 3]`` uint8 RGB with even ``H`` and ``W`` (yuv420p).
    An existing file is never overwritten; a failed encode leaves no file behind.
    """
    path = Path(path)
    frames = np.asarray(frames)
    if fps <= 0:
        raise ValueError("Playback FPS must be positive")
    if (frames.ndim != 4 or frames.shape[0] != FRAME_COUNT or frames.shape[-1] != 3
            or min(frames.shape[1:3]) <= 0 or frames.dtype != np.uint8):
        raise ValueError(f"Expected {FRAME_COUNT} uint8 RGB frames shaped [{FRAME_COUNT}, H, W, 3]")
    height, width = frames.shape[1:3]
    if height % 2 or width % 2:
        raise ValueError("H.264 yuv420p output needs an even frame height and width")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing video: {path}")

    if path.suffix.lower() != ".mp4":
        raise ValueError(f"Video path must end with .mp4: {path}")
    # Keep the .mp4 suffix so ffmpeg still selects the MP4 container for the temporary file.
    partial = path.with_name(f"{path.stem}.partial{path.suffix}")
    try:
        with imageio.get_writer(partial, fps=fps, codec="libx264",
                                macro_block_size=None,
                                ffmpeg_params=["-crf", str(crf), "-pix_fmt", "yuv420p",
                                               "-movflags", "+faststart"]) as writer:
            for frame in frames:
                writer.append_data(frame)
        with imageio.get_reader(partial) as reader:
            metadata = reader.get_meta_data()
            count = sum(1 for _ in reader)
        if count != FRAME_COUNT or abs(metadata["fps"] - fps) > 0.01:
            raise RuntimeError(f"Invalid exported video: {path}, frames={count}, fps={metadata['fps']}")
        if list(metadata["size"]) != [width, height]:
            raise RuntimeError(f"Invalid exported video size: {path}, size={metadata['size']}")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return {
        "format": "MP4", "codec": "h264", "crf": crf, "pix_fmt": "yuv420p",
        "frames": count, "fps": fps, "size": [int(width), int(height)], "file": path.name,
    }
