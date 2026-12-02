# Third-party notices

NVIDIA-authored Rover source is provided under [Apache License 2.0](LICENSE).
Copied and adapted components retain their upstream copyrights and license terms.
The six Apache-licensed components below use the complete text in
[LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt). CLIP and OpenCLIP use the
MIT notices in [LICENSES/CLIP-MIT.txt](LICENSES/CLIP-MIT.txt) and
[LICENSES/OpenCLIP-MIT.txt](LICENSES/OpenCLIP-MIT.txt).
Preserve these notices and the copyright and modification notices in source files
when redistributing the code.

## Included source

The links below provide versioned upstream license and source references.

- DiffSynth-Studio
  Full license text: `LICENSES/Apache-2.0.txt`
  Upstream license: modelscope/DiffSynth-Studio@5f68727a (https://github.com/modelscope/DiffSynth-Studio/blob/5f68727ad31c07ea3ce45f6dab2787854a711a19/LICENSE)
  Included use: Model loading, Wan components, utilities, scheduling, and pipeline code.

- Wan2.1
  Full license text: `LICENSES/Apache-2.0.txt`
  Upstream license: Wan-Video/Wan2.1@9737cba9 (https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/LICENSE.txt)
  Included use: Wan DiT, VAE, text/image encoders, and tokenizer code.

- CLIP
  Full license text: `LICENSES/CLIP-MIT.txt`
  Upstream license: openai/CLIP@d05afc43 (https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/LICENSE)
  Included use: Portions of the image encoder.

- OpenCLIP
  Full license text: `LICENSES/OpenCLIP-MIT.txt`
  Upstream license: mlfoundations/open_clip@7067b350 (https://github.com/mlfoundations/open_clip/blob/7067b350050dc409bfdfdbb3f0cc6c9a1651c000/LICENSE)
  Included use: Portions of the image encoder.

- Transformers
  Full license text: `LICENSES/Apache-2.0.txt`
  Upstream license: huggingface/transformers@a22a4378 (https://github.com/huggingface/transformers/blob/a22a4378d97d06b7a1d9abad6e0086d30fdea199/LICENSE)
  Included use: T5 and XLM-R encoder portions.

- GEN3C
  Full license text: `LICENSES/Apache-2.0.txt`
  Upstream license: nv-tlabs/GEN3C@db2ffe12 (https://github.com/nv-tlabs/GEN3C/blob/db2ffe12ced12ddafcec5e0422ee46ce8520746b/LICENSE)
  Included use: NVIDIA geometry utilities in rover/geometry.py.

- Lyra 2.0
  Full license text: `LICENSES/Apache-2.0.txt`
  Upstream license: nv-tlabs/lyra@9fffc9ad (https://github.com/nv-tlabs/lyra/blob/9fffc9adc37004091ecf26ef03abfb3abdf4d59a/Lyra-2/LICENSE)
  Included use: NVIDIA geometry/depth-cleanup utilities in rover/geometry.py.

- Vista4D
  Full license text: `LICENSES/Apache-2.0.txt`
  Upstream license: Eyeline-Labs/Vista4D@0aebdee6 (https://github.com/Eyeline-Labs/Vista4D/blob/0aebdee6384af74868c1ce392719bbe619a405ef/LICENSE)
  Included use: Camera UI server and React frontend in camera_ui/.

Copyright statements accompanying the shared Apache license:

- DiffSynth-Studio: Copyright [2023] [Zhongjie Duan]
- Transformers: Copyright 2018- The Hugging Face team. All rights reserved.

Wan-derived files retain the Alibaba Wan Team notices; T5/XLM-R-derived portions
also retain the applicable earlier authors' notices. The image encoder includes
the CLIP and OpenCLIP MIT notices in its source header as well as in the full
license files identified above.

GEN3C and Lyra code is NVIDIA-authored and retains the applicable 2025 and 2026
copyrights.

## Model and framework source mapping

- rover/models/model_manager.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/models/model_manager.py (https://github.com/modelscope/DiffSynth-Studio/blob/5f68727ad31c07ea3ce45f6dab2787854a711a19/diffsynth/models/model_manager.py)
  Notes: Modified by NVIDIA for Rover: restrict loading to the inference models and add rank-zero logging.

- rover/models/utils.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/models/utils.py (https://github.com/modelscope/DiffSynth-Studio/blob/1384de03538510dc3a536bdd1ac041bfbedcb9bb/diffsynth/models/utils.py)
  Notes: Modified for Rover: retain the inference weight-loading utilities and remove unused imports and helpers.

- rover/models/wan_video_dit.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/models/wan_video_dit.py (https://github.com/modelscope/DiffSynth-Studio/blob/5f68727ad31c07ea3ce45f6dab2787854a711a19/diffsynth/models/wan_video_dit.py); Wan-Video/Wan2.1 / wan/modules/model.py (https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/modules/model.py)
  Notes: Modified by NVIDIA for Rover: add camera and source-frame conditioning, warped-frame guidance, and packed attention paths.

- rover/models/wan_video_text_encoder.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/models/wan_video_text_encoder.py (https://github.com/modelscope/DiffSynth-Studio/blob/5f68727ad31c07ea3ce45f6dab2787854a711a19/diffsynth/models/wan_video_text_encoder.py); Wan-Video/Wan2.1 / wan/modules/t5.py (https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/modules/t5.py); huggingface/transformers / src/transformers/models/t5/modeling_t5.py (https://github.com/huggingface/transformers/blob/a22a4378d97d06b7a1d9abad6e0086d30fdea199/src/transformers/models/t5/modeling_t5.py)
  Notes: Implementation retained with attribution and license notices.

- rover/models/wan_video_image_encoder.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/models/wan_video_image_encoder.py (https://github.com/modelscope/DiffSynth-Studio/blob/5f68727ad31c07ea3ce45f6dab2787854a711a19/diffsynth/models/wan_video_image_encoder.py); Wan-Video/Wan2.1 / wan/modules/clip.py (https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/modules/clip.py); Wan-Video/Wan2.1 / wan/modules/xlm_roberta.py (https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/modules/xlm_roberta.py); huggingface/transformers / src/transformers/models/xlm_roberta/modeling_xlm_roberta.py (https://github.com/huggingface/transformers/blob/a22a4378d97d06b7a1d9abad6e0086d30fdea199/src/transformers/models/xlm_roberta/modeling_xlm_roberta.py); openai/CLIP / LICENSE (https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/LICENSE); mlfoundations/open_clip / LICENSE (https://github.com/mlfoundations/open_clip/blob/7067b350050dc409bfdfdbb3f0cc6c9a1651c000/LICENSE)
  Notes: Modified for Rover: retain the inference image encoder and remove unrelated encoder variants.

- rover/models/wan_video_vae.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/models/wan_video_vae.py (https://github.com/modelscope/DiffSynth-Studio/blob/5f68727ad31c07ea3ce45f6dab2787854a711a19/diffsynth/models/wan_video_vae.py); Wan-Video/Wan2.1 / wan/modules/vae.py (https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/modules/vae.py)
  Notes: Modified by NVIDIA for Rover: limit VAE progress output to the main distributed process and retain the inference VAE paths.

- rover/models/__init__.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/models/__init__.py (https://github.com/modelscope/DiffSynth-Studio/blob/5f68727ad31c07ea3ce45f6dab2787854a711a19/diffsynth/models/__init__.py)
  Notes: Modified for Rover: export only ModelManager and load_state_dict.

- rover/configs/model_config.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/configs/model_config.py (https://github.com/modelscope/DiffSynth-Studio/blob/8332ecebb70664606e7ff9c4c11feee276744b14/diffsynth/configs/model_config.py)
  Notes: Modified for Rover: retain only the Wan model registry entries required for inference.

- rover/prompters/wan_prompter.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/prompters/wan_prompter.py (https://github.com/modelscope/DiffSynth-Studio/blob/5f68727ad31c07ea3ce45f6dab2787854a711a19/diffsynth/prompters/wan_prompter.py); Wan-Video/Wan2.1 / wan/modules/tokenizers.py (https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/modules/tokenizers.py)
  Notes: Modified for Rover: remove unused BasePrompter inheritance and prompt-processing hooks.

- rover/prompters/__init__.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/prompters/__init__.py (https://github.com/modelscope/DiffSynth-Studio/blob/5f68727ad31c07ea3ce45f6dab2787854a711a19/diffsynth/prompters/__init__.py)
  Notes: Modified for Rover: retain only the WanPrompter export.

- rover/schedulers/flow_match.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/schedulers/flow_match.py (https://github.com/modelscope/DiffSynth-Studio/blob/1a7f482fbd31e345684b7f7c716397826ed1aaca/diffsynth/schedulers/flow_match.py)
  Notes: Modified for Rover: retain inference scheduling and omit training/noise helpers.

- rover/schedulers/__init__.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/schedulers/__init__.py (https://github.com/modelscope/DiffSynth-Studio/blob/5f68727ad31c07ea3ce45f6dab2787854a711a19/diffsynth/schedulers/__init__.py)
  Notes: Modified for Rover: retain only the FlowMatchScheduler export.

- rover/vram_management/layers.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/vram_management/layers.py (https://github.com/modelscope/DiffSynth-Studio/blob/c63d474b6090b5c78cf1a28f39589e3f5652bf26/diffsynth/vram_management/layers.py)
  Notes: Implementation retained with attribution and license notices.

- rover/vram_management/__init__.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/vram_management/__init__.py (https://github.com/modelscope/DiffSynth-Studio/blob/5f68727ad31c07ea3ce45f6dab2787854a711a19/diffsynth/vram_management/__init__.py)
  Notes: Modified for Rover: omit the unused gradient-checkpointing exports.

- rover/utils/__init__.py
  Reference source: modelscope/DiffSynth-Studio / diffsynth/utils/__init__.py (https://github.com/modelscope/DiffSynth-Studio/blob/1313f4dd63d3e46d7dac532083f4886118641262/diffsynth/utils/__init__.py)
  Notes: Modified for Rover: retain inference utilities and correct the separate_cfg attribute spelling.

- rover/pipelines/rover.py
  Reference source: DiffSynth pipeline (https://github.com/modelscope/DiffSynth-Studio/blob/1313f4dd63d3e46d7dac532083f4886118641262/diffsynth/pipelines/wan_video_new.py)
  Notes: Simplified and extended for Rover inference and conditioning.

- rover/pipelines/rover_units.py
  Reference source: DiffSynth pipeline (https://github.com/modelscope/DiffSynth-Studio/blob/1313f4dd63d3e46d7dac532083f4886118641262/diffsynth/pipelines/wan_video_new.py)
  Notes: Simplified and extended for Rover inference and conditioning.

## Geometry source mapping

rover/geometry.py adapts
GEN3C geometry (https://github.com/nv-tlabs/GEN3C/blob/db2ffe12ced12ddafcec5e0422ee46ce8520746b/cosmos_predict1/diffusion/inference/forward_warp_utils_pytorch.py)
and Lyra 2.0 geometry (https://github.com/nv-tlabs/lyra/blob/9fffc9adc37004091ecf26ef03abfb3abdf4d59a/Lyra-2/lyra_2/_src/datasets/forward_warp_utils_pytorch.py).
Rover changes include depth cleanup, numerical safeguards, and source/target
coordinate conditioning.

## Camera UI source mapping

camera_ui/ adapts the Vista4D Camera UI
(https://github.com/Eyeline-Labs/Vista4D/tree/0aebdee6384af74868c1ce392719bbe619a405ef/cam_ui).
Vista4D's LICENSE does not name a copyright holder beyond the Apache-2.0 template.

Copied from Vista4D without code changes:
camera_ui/react_app/src/App.css, AppBackground.css, AppBackground.tsx, AppHeader.css,
AppHeader.tsx, main.tsx and Timeline.css.

Modified by NVIDIA for Rover:
- camera_ui/server/main.py (from cam_ui/python_server/main.py): TAR/NPZ scene loading,
  object-centric orbit controls and target-camera export; point-cloud edits,
  static-background and DSE camera tools removed.
- camera_ui/startup.sh: server location, environment-overridable ports, optional Pi3
  cameras, prebuilt-frontend fallback, configurable startup timeout, and exit when a
  server stops.
- camera_ui/react_app/src/App.tsx: TAR/NPZ scene loading, object-orbit panel in place
  of the edits panel, shared API helper, and reattaching to a loaded scene after a
  page refresh.
- camera_ui/react_app/src/Timeline.tsx: shared API helper; static-background and DSE
  camera controls removed.
- camera_ui/react_app/src/index.css: system fonts instead of the bundled Futura and
  JetBrains Mono fonts.
- camera_ui/react_app/vite.config.js: default ports, network binding and API proxy
  target; tunnel host list and font serving removed.
- camera_ui/react_app/src/vite-env.d.ts: FastAPI port constant.
- camera_ui/react_app/index.html: page title.
- camera_ui/react_app/package.json: package name. package-lock.json was regenerated
  for the Rover package (npm lockfile v3).

NVIDIA-authored Camera UI files: camera_ui/server/loader.py,
camera_ui/react_app/src/api.ts and camera_ui/react_app/src/OrbitControls.{tsx,css}.

## Python dependencies

Packages installed from `requirements.txt` and the lock file retain their own licenses
and notices. `imageio-ffmpeg` installs a prebuilt FFmpeg
binary that is used to encode the MP4 outputs; FFmpeg carries its own license terms.
The Camera UI frontend installs npm packages listed in
camera_ui/react_app/package-lock.json; they retain their own licenses.
