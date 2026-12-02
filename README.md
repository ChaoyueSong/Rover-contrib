<h1 align="center">Rover: Interaction-Preserving Video Reshooting</h1>

<p align="center">
  <a href="https://chaoyuesong.github.io/">Chaoyue Song</a><sup>1,2</sup>,
  <a href="https://scholar.google.ca/citations?user=CZ9wBBoAAAAJ&amp;hl=en">Tianshi Cao</a><sup>1</sup>,
  <a href="https://kangxue.org/">Kangxue Yin</a><sup>1</sup>,
  <a href="https://shengyuh.github.io/">Shengyu Huang</a><sup>1</sup>,
  <a href="https://www.cs.toronto.edu/~shenti11/">Tianchang Shen</a><sup>1</sup>,<br>
  <a href="https://zgojcic.github.io/">Zan Gojcic</a><sup>1</sup>,
  <a href="https://fayaoliu.github.io/">Fayao Liu</a><sup>3</sup>,
  <a href="https://guosheng.github.io/">Guosheng Lin</a><sup>2</sup>,
  <a href="https://jiawei-ren.github.io/">Jiawei Ren</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> NVIDIA &nbsp; <sup>2</sup> Nanyang Technological University &nbsp; <sup>3</sup> A*STAR
</p>

https://github.com/user-attachments/assets/b1116aa1-7017-4b8f-98cd-0897be9eb74e

<p align="center">
  <a href="https://research.nvidia.com/labs/sil/projects/rover">Project</a> |
  <a href="https://research.nvidia.com/labs/sil/projects/rover/assets/paper/Rover.pdf">Paper</a> |
  <a href="https://huggingface.co/chaoyue7/Rover">Weights</a> |
  <a href="https://huggingface.co/datasets/chaoyue7/Rover-Eval-data">Eval Data</a>
</p>

**Given a source video and a target camera trajectory, Rover synthesizes new views while preserving contact, motion, and object state.**

## Installation

We tested Rover on Linux with **Python 3.10.19**, **PyTorch 2.10.0 (CUDA 12.8)**,
and an **NVIDIA A100** GPU.

```sh
conda env create -f environment.yml
conda activate rover
```

Direct dependencies are pinned in [requirements.txt](requirements.txt).
An exact Linux/Python 3.10/CUDA 12.8 package lock is available in
[requirements-linux-py310-cu128.lock](requirements-linux-py310-cu128.lock).

## Model weights

Download the Wan2.1 I2V base weights. Their frozen parameters are still required
even though Rover supplies a fine-tuned DiT checkpoint:

```sh
hf download Wan-AI/Wan2.1-I2V-14B-480P --local-dir checkpoints/Wan2.1-I2V-14B-480P
```

Download the Rover checkpoint:

```sh
hf download chaoyue7/Rover --local-dir checkpoints/Rover
```

## Prepare inputs

Load an RGB TAR (`images/<numeric-index>.png` or `.jpg`) and a DA3 NPZ containing
`depth`, `extrinsics` (world-to-camera), and `intrinsics` into the Camera UI.
Annotate the target camera trajectory and export it as a target-camera NPZ
containing `cam_c2w` (camera-to-world), then pass all three files to inference.
This input mode uses source intrinsics for both views, scaled to the inference
resolution.

Alternatively, use `prepare_input.py` with the same input arguments and
`--output example/input.npz`, then run inference with `--input example/input.npz`.
The packed NPZ contains:

| Key | Shape | Meaning |
| --- | --- | --- |
| `rgb` | `[49,H,W,3]`, uint8 | RGB, not BGR |
| `depth` | `[49,H,W]` | Camera-Z depth; 0 marks missing depth |
| `source_w2c` | `[49,3,4]` or `[49,4,4]` | OpenCV world-to-camera |
| `source_K` | `[49,3,3]` | Source intrinsics in pixels |
| `target_c2w` | `[49,4,4]` | OpenCV camera-to-world |
| `target_K` | `[49,3,3]` | Target intrinsics in pixels |

Depth and camera translations must use the same scale. Source and target cameras
must share a world coordinate system, and all arrays must be temporally aligned.
The default resolution is **832×480 (W×H)**; set the corresponding height and width
for portrait inputs, with matching RGB, depth, and intrinsics.

## Inference

Four examples are included in
[Rover-Eval-data](https://huggingface.co/datasets/chaoyue7/Rover-Eval-data):

- [Opening a drawer (EgoDex)](https://huggingface.co/datasets/chaoyue7/Rover-Eval-data/tree/main/EgoDex/Opening_a_drawer)
- [Placing a brush in a bowl (VITRA)](https://huggingface.co/datasets/chaoyue7/Rover-Eval-data/tree/main/VITRA/Placing_a_brush_in_a_bowl)
- [Opening a stapler (REACTO)](https://huggingface.co/datasets/chaoyue7/Rover-Eval-data/tree/main/Articulated%20Object/Opening_a_stapler)
- [Peeling a kiwi (WhereToChange)](https://huggingface.co/datasets/chaoyue7/Rover-Eval-data/tree/main/WhereToChange/Peeling_a_kiwi)

Each contains `input.tar`, `input.npz` (DA3 depth and cameras), and `target_camera.npz`.

```sh
for case in "EgoDex/Opening_a_drawer" "VITRA/Placing_a_brush_in_a_bowl" \
            "Articulated Object/Opening_a_stapler" "WhereToChange/Peeling_a_kiwi"; do
  hf download chaoyue7/Rover-Eval-data --repo-type dataset \
    --include "$case/*" --local-dir data/Rover-Eval-data
done

case="WhereToChange/Peeling_a_kiwi"
python infer.py \
  --base-model checkpoints/Wan2.1-I2V-14B-480P \
  --checkpoint checkpoints/Rover/rover.safetensors \
  --tar "data/Rover-Eval-data/$case/input.tar" \
  --depth "data/Rover-Eval-data/$case/input.npz" \
  --target-camera "data/Rover-Eval-data/$case/target_camera.npz" \
  --output "outputs/$case" --seed 1 --steps 50 --fps 8 --source-cfg 1.5
```

Set `case` to another example folder to run it.

We use **source CFG 1.5 by default**. If the generated video shows unusual texture
artifacts, try **no CFG** by setting `--source-cfg 1.0`.

Outputs are `input.mp4`, `warp.mp4`, `gen.mp4`, `comparison.mp4` and `manifest.json`.
The comparison is vertically stacked **input / warp / gen**. All videos contain
49 frames at the same FPS. Use a new or empty output directory.

## Camera UI

The camera editor displays the source point cloud and lets you capture keyframes
for a target trajectory. It runs in the `rover` environment without a GPU.

Based on [Vista4D](https://github.com/Eyeline-Labs/Vista4D)'s editor, Rover adds **object-centric camera controls** for
azimuth, elevation, and distance around a fixed center estimated from the
first-frame point cloud.

Install Node.js 20 or later with npm, then launch from the repository root:

```bash
bash camera_ui/startup.sh
```

Open `http://localhost:9999`. For a remote server, forward all three ports:

```bash
ssh -N -L 9997:127.0.0.1:9997 -L 9998:127.0.0.1:9998 -L 9999:127.0.0.1:9999 <server>
```

1. Put `input.tar` and `depth_camera.npz` in one folder and load its **absolute
   server path**. The folder should contain exactly one tar and one NPZ. Prepare
   49 aligned frames when using the inference entry point above.
2. Scrub the timeline. Use **Object orbit** for azimuth, elevation and distance,
   or **Free camera** to translate and change the rotation center using Viser's
   **Orbit Origin Tool**. Capture keyframes at the desired frames.
3. Preview with **Auto-follow camera**, then **Export cameras**. Exports go to
   `camera_ui/exported_cameras/`, prefixed with the input name. Pass the exported
   file to `infer.py --target-camera`.

Optionally use [SAM3](https://github.com/facebookresearch/sam3) to segment the
object. Save one aligned mask per RGB frame as `masks/0000.png`, etc., inside
`input.tar` (foreground 255, background 0). The first-frame mask helps set the
orbit center; depth and camera parameters stay in `depth_camera.npz`.

## Dataset: ObjAlive

ObjAlive broadens interaction coverage with articulation, deformation, fluid motion,
and state changes. Starting from object-centric images, we construct event prompts,
generate videos, and filter their quality through the pipeline below.

![ObjAlive data construction pipeline and interaction and dynamics coverage](assets/objalive-data-construction.png)

The interaction and dynamics coverage counts shown above are rough estimates.

We release the prompt records in [ObjAlive_data_list.json](ObjAlive_data_list.json).
Each record contains a unique `id`, an `image_source` object, and an `i2v_prompt`.
Dataset sources identify the dataset, instance (`sample_id`), category metadata,
and frame index. T2I sources provide the original `t2i_prompt`.
Obtain source images from their respective datasets
under the applicable source-data terms.
You can generate videos from the source images and I2V prompts using
[Wan2.2-I2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B) or
[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3).

## Acknowledgements

We are grateful to the authors and maintainers of the following projects for
sharing their code and research:

- [Wan2.1](https://github.com/Wan-Video/Wan2.1) and
  [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) for the video
  backbone and inference components.
- [Lyra 2.0](https://github.com/nv-tlabs/lyra/tree/main/Lyra-2),
  [GEN3C](https://github.com/nv-tlabs/GEN3C), and
  [CameraCtrl](https://github.com/hehao13/CameraCtrl) for camera-conditioning and
  geometry-processing references and utilities.
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) for depth
  and camera estimation during input preparation.
- [Qwen-Image](https://github.com/QwenLM/Qwen-Image),
  [Wan2.2](https://github.com/Wan-Video/Wan2.2), and
  [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) for the models used to construct
  our ObjAlive dataset.
- [Vista4D](https://github.com/Eyeline-Labs/Vista4D) for the Camera UI used to
  annotate target camera trajectories.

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
| DiffSynth-Studio, Wan2.1, Transformers, GEN3C, Lyra 2.0 and Vista4D | Apache-2.0 | [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) |
| CLIP portions of `rover/models/wan_video_image_encoder.py` | MIT | [LICENSES/CLIP-MIT.txt](LICENSES/CLIP-MIT.txt) |
| OpenCLIP portions of `rover/models/wan_video_image_encoder.py` | MIT | [LICENSES/OpenCLIP-MIT.txt](LICENSES/OpenCLIP-MIT.txt) |

User-provided inputs and model weights retain their own applicable terms.

Contributions follow the [DCO and review process](CONTRIBUTING.md).
