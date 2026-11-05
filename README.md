# Rover: Interaction-Preserving Video Reshooting

Rover generates a 49-frame novel-view sequence from an input interaction video,
aligned depth and cameras, and a target camera trajectory. The source package
contains inference and input preparation. It uses user-provided data and
separately supplied model weights.

## Installation

Use Linux, Python 3.10.19, and an NVIDIA GPU with CUDA 12.8.

```sh
conda env create -f environment.yml
conda activate rover
```

Direct dependencies are pinned in [requirements.txt](requirements.txt).
An exact Linux/Python 3.10/CUDA 12.8 package lock is available in
[requirements-linux-py310-cu128.lock](requirements-linux-py310-cu128.lock).

## Model weights

Supply the Wan2.1-I2V-14B-480P base weights and the compatible Rover checkpoint
under their respective licenses. No weights are distributed here.

Download the base weights from the [official Wan model repository](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P):

```sh
hf download Wan-AI/Wan2.1-I2V-14B-480P --local-dir checkpoints/Wan2.1-I2V-14B-480P
```

Pass the Rover checkpoint's local path with `--checkpoint`. Frozen base parameters remain
necessary even when the Rover checkpoint provides fine-tuned DiT parameters.

## Prepare inputs

Use 1–49 aligned RGB frames with corresponding depth, intrinsics and source/target
camera poses. Inference repeats the last aligned entry to pad short inputs to 49
frames. Image height and width must be multiples of 16; the default is 480 by 832.
Depth and camera translations must use the same scale and coordinate system.

A packed NPZ must contain:

| Key | Shape / convention |
| --- | --- |
| `rgb` | `[N,H,W,3]`, uint8 RGB |
| `depth` | `[N,H,W]`, camera-Z depth; 0 denotes missing depth |
| `source_w2c` | `[N,3,4]` or `[N,4,4]`, OpenCV world-to-camera |
| `source_K` | `[N,3,3]`, pixel intrinsics |
| `target_c2w` | `[N,4,4]`, OpenCV camera-to-world |
| `target_K` | `[N,3,3]`, pixel intrinsics |

Alternatively, pack your own RGB TAR and camera files:

```sh
python prepare_input.py \
  --tar /path/to/input.tar \
  --depth /path/to/depth_camera.npz \
  --target-camera /path/to/target_camera.npz \
  --output /path/to/input.npz
```

The TAR contains `images/<numeric-index>.png` or `.jpg`. The depth NPZ contains
`depth`, `extrinsics` (world-to-camera), and `intrinsics`. The target-camera NPZ
contains `cam_c2w`; target intrinsics use the scaled source intrinsics in this mode.

## Inference

```sh
python infer.py \
  --base-model checkpoints/Wan2.1-I2V-14B-480P \
  --checkpoint /path/to/rover.safetensors \
  --input /path/to/input.npz \
  --output outputs/my_sequence \
  --seed 1 --steps 50 --fps 8 --source-cfg 1.5
```

The output contains `input/`, `warp/`, `gen/` and `comparison/`, each with lossless
PNG frames `0000.png` through `0048.png`, plus `manifest.json` with ordering, frame
counts, playback FPS, settings and a generated-frame checksum. Comparison frames
vertically stack input, warp and generation. Use a new or empty output directory.

Source CFG 1.5 is the default; try `--source-cfg 1.0` if texture artifacts occur.
To use separate input files directly, replace `--input` with `--tar`, `--depth`
and `--target-camera`, and set `--height`/`--width` as needed.

## Tests

```sh
python -m unittest discover -s tests -v
```

CPU tests cover input preparation, denoiser shapes, camera and checkpoint
interfaces, and lossless PNG output.

## Citation

```bibtex
@misc{rover2026,
  title = {Rover: Interaction-Preserving Video Reshooting},
  author = {Chaoyue Song and Tianshi Cao and Kangxue Yin and Shengyu Huang and Tianchang Shen and Zan Gojcic and Fayao Liu and Guosheng Lin and Jiawei Ren},
  year = {2026},
  note = {Research software}
}
```

## License and contributions

NVIDIA-authored code is provided under [Apache-2.0](LICENSE). Copied/adapted source
retains its upstream terms and copyrights, documented in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [LICENSES/](LICENSES/).

The distributed upstream license files are:

| Incorporated source | License | License file |
| --- | --- | --- |
| DiffSynth-Studio, Wan2.1, Transformers, GEN3C and Lyra 2.0 | Apache-2.0 | [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) |
| CLIP portions of `rover/models/wan_video_image_encoder.py` | MIT | [LICENSES/CLIP-MIT.txt](LICENSES/CLIP-MIT.txt) |
| OpenCLIP portions of `rover/models/wan_video_image_encoder.py` | MIT | [LICENSES/OpenCLIP-MIT.txt](LICENSES/OpenCLIP-MIT.txt) |

User-provided inputs and model weights retain their own applicable terms.

Contributions follow the [DCO and review process](CONTRIBUTING.md).
