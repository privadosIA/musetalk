# Test fixtures

Small reference data the parity tests compare the C# code with (`tests/MuseTalk.Tests/Support/Fixtures.cs`). Total under 30 MB. They are made once, on the server, by
`tools/golden_run.py` (see `tools/README.md`); each run writes a `manifest.json` with the versions it saw, the SHA-256 of its inputs and of every file it wrote.

## The clip

- `clip.mp4`: 50 frames, 25 fps, 896x896, a face with the mouth closed (verse 1 of the study's clip, 0.25 s to 2.25 s, cut by the agent and approved by the owner on 2026-12-10).
- `voice.wav`: the 2 s vocal stem of the same seconds (44.1 kHz).
- `landmarks478.npy`: the 478 MediaPipe Face Landmarker points of every frame (`tools/mediapipe_reference.py`), the input of `tools/fit_landmark_map.py`.

## `cpu-fp32/`: the original MuseTalk 1.5, fp32 on the CPU

Pinned upstream commit: `third_party/REVISION` (`c7513c27150a86d8c11222a5058940269fd06196`); environment: the study's container (`tools/README.md`); seed 0 for the latents the original draws at random.
The run goes over all 50 frames, but the per-frame images and tensors keep every 5th frame and always the last (`--frame-step 5`): **row `k` of a per-frame `.npy` is frame
`frame_indices.npy[k]`**, and the PNG names carry the frame number.

| File | What |
|---|---|
| `frame_indices.npy` | The kept frames (0, 5, ..., 45, 49). |
| `landmarks68.npy`, `boxes_original.npy`, `boxes_rule.npy`, `box_rule_matches.npy` | The original's 68 DWPose face points, its face box, the box rule re-stated, and whether they are equal (all 50 frames, 50/50 equal). |
| `crops/` | 256x256 crops (v15: `extra_margin` 10, Lanczos, aspect ratio not kept). |
| `latents_*.npy` | VAE latents (times the scaling factor): mean and standard deviation of the masked and the reference crop, and the original's sampled 8-channel UNet input. |
| `pred_latents.npy`, `decoded/` | The UNet output and its VAE decode. |
| `masks/`, `final_lower/`, `blend_boxes.npy` | The blend mask the original used, the lower half of the final frames, and the boxes (`blend_boxes.npy` has all 50 rows). |
| `audio16k.npy`, `mel.npy`, `whisper_hidden.npy` | The original's 16 kHz signal, its log-mel (first 256 frames) and the whisper-tiny hidden states (all five), not per frame. |
| `whisper_chunks.npy`, `whisper_chunks_fps30.npz` | The per-frame audio windows `(kept frames, 50, 384)` at 25 fps, and a subset at 30 fps (the study ran its clip at 30). |

## `cuda-fp16/`: the same, fp16 on CUDA, fewer stages (`--minimal`)

Landmarks, boxes, crops, latents, UNet output and its decode, for the fp16 parity tests (task 3.2).
