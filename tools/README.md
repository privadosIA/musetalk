# tools/: Python for development only

Nothing here runs at runtime: the .NET program never calls Python. These scripts export the models to ONNX once, and make the reference
fixtures (the "golden run") the C# code is compared with. Versions are pinned.

| Script | What | Where it runs | Environment |
|---|---|---|---|
| `export_onnx.py` | `unet`, `vae_encoder`, `vae_decoder`, `whisper_tiny_encoder` (fp32 and fp16) and the three face models (short- and full-range BlazeFace, the Face Landmarker) to ONNX; writes `models.json` | where the weights are (the server), or the Mac for `--only face` | `requirements-torch.txt` / `requirements-face.txt` |
| `mediapipe_reference.py` | the 478 MediaPipe landmarks per frame of the fixture clip | the Mac | `requirements-face.txt` |
| `golden_run.py` | the original MuseTalk 1.5 pipeline, stage by stage, on the fixture clip | **the server**, in the study's container | the container (below) |
| `detection_rate.py` | the detection rate of BlazeFace short and full range on the Veritmo spike's video (every 12th frame of its five versions), with the Face Landmarker as judge; exit 1 if full range gives a face in under 90 % of the frames with a face of 60 px or more | any machine with the spike's folder (not in the repository) | `requirements-face.txt` (ai-edge-litert, numpy, pillow) |
| `fit_landmark_map.py` | picks the MediaPipe vertices for the four quantities of the face-box rule (design D1.3) | the Mac | `requirements-face.txt` (numpy only) |

Nothing is downloaded by the scripts; weights are never written inside the repository (`export_onnx.py` refuses an `--out` inside it).

## Pins

- **MuseTalk**: `TMElyralab/MuseTalk` at `c7513c27150a86d8c11222a5058940269fd06196` (`third_party/REVISION`); its weights `b32b9e5e6dcb70f4c9206ca35d094a6e9eec5975`.
- **Components** (Hugging Face revisions fetched by Veritmo's study, `scripts/study-lipsync/musetalk/fetch.py`): `stabilityai/sd-vae-ft-mse`
  `31f26fdeee1355a5c34592e401dd41e45d25a493`, `openai/whisper-tiny` `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`, `yzd-v/DWPose`
  `1a7144101628d69ee7a3768d1ee3a094070dc388` (golden run only). The SHA-256 of every weights file used is in `manifest.json` of each golden run and
  in `models.json` (`source_file_sha256`).
- **MediaPipe** (`face_landmarker.task`, `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task`):
  SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` (3 758 596 bytes). Inside: `face_detector.tflite`
  `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f` (identical to the stand-alone `blaze_face_short_range.tflite`) and
  `face_landmarks_detector.tflite` `c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5`. Only float16 variants exist (the float32 URLs answer 404).
- **BlazeFace full range** (`face_detection_full_range.tflite`, `https://storage.googleapis.com/mediapipe-assets/face_detection_full_range.tflite`): SHA-256
  `3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b` (1 083 786 bytes). Not inside the `.task` bundle. 192x192 input, 2304 anchors. Licence in `THIRD_PARTY.md`.
- **Golden-run environment**: the container of the study (`veritmo-study/lipsync-musetalk:1`, built from Veritmo's
  `scripts/study-lipsync/musetalk/Dockerfile`): CUDA 12.8, torch 2.7.1 (cu128), torchvision 0.22.1, mmcv 2.0.1 built from source for sm_89 and sm_120 with
  its C++14 flag changed to C++17, mmdet 3.1.0, mmpose 1.1.0, diffusers 0.30.2, transformers 4.39.2, numpy 1.26.4 and the rest of MuseTalk's `requirements.txt`.
  Each golden run writes the versions it saw into its `manifest.json`.
- **Export environments** (`requirements-torch.txt`, `requirements-face.txt`): exact pins of the sets tested on macOS arm64 with Python 3.11 on 2026-12-10.
  Torch side tested with small random models only; the real weights are exported on the server.

## Export

```bash
python3.11 -m venv .venv && . .venv/bin/activate         # .venv/ is ignored by git
pip install -r tools/requirements-face.txt                 # or requirements-torch.txt
python tools/export_onnx.py --only face --face-task face_landmarker.task --face-full-range-tflite face_detection_full_range.tflite --out ~/musetalk-models/onnx
python tools/export_onnx.py --only face-full-range --face-full-range-tflite face_detection_full_range.tflite --out ~/musetalk-models/onnx   # only the full-range detector
python tools/export_onnx.py --only vae,whisper,unet --weights $LIPSYNC_WEIGHTS/musetalk/models --out ~/musetalk-models/onnx
```

- Output names: `<model>.fp32.onnx` and `<model>.fp16.onnx` (fp16 keeps float32 inputs and outputs, converted with ONNX Runtime's own converter);
  the face models are `face_detector.onnx` (short range), `face_detector_full_range.onnx` and `face_landmarker.onnx` (NHWC float32, as their `.tflite` files). The UNet is over 2 GB: its weights are in
  one file `unet.fp32.onnx.data` next to the `.onnx` (keep both together; both are in `models.json`).
- Every export is run through ONNX Runtime and compared with its source (PyTorch, or LiteRT for the `.tflite`); it fails under cos 0.9999 (fp32) or 0.995 (fp16).
- **Reproducible**: the script fixes `PYTHONHASHSEED=0` (it re-executes itself), and the tf2onnx output is canonicalised (internal names, initializer
  order, dynamic dimension names), so exporting twice gives the same bytes. Checked on 2026-12-10 for the face models (the real ones) and for small random UNet, VAE
  and Whisper models, including the external-data path.
- `models.json` keeps the entries of every run (merging), so the two environments can add theirs: file, model, precision, SHA-256, size, source, source file SHA-256, licence.
- The model wrappers: `unet` takes `(latents (B,8,32,32), audio (B,50,384))` and has MuseTalk's constant positional encoding and timestep 0 inside; `vae_encoder`
  gives `(latent_mean, latent_std)`, both already times the scaling factor (the port uses the mean: design D1.4); `vae_decoder` takes scaled latents and gives an
  image in about [-1, 1]; `whisper_tiny_encoder` takes `(B,80,3000)` and gives the five hidden states stacked `(B,1500,5,384)`.
- Known risk, not yet measured on the real UNet: the fp16 conversion of attention. The parity test of task 3.2 (cos >= 0.995) is what decides.

## Landmark mapping (design D1.3)

```bash
python tools/mediapipe_reference.py --clip tests/fixtures/clip.mp4 --task face_landmarker.task --out tests/fixtures/landmarks478.npy
python tools/fit_landmark_map.py --original tests/fixtures/cpu-fp32/landmarks68.npy --mediapipe tests/fixtures/landmarks478.npy --out tools/landmark_map.json
```

`fit_landmark_map.py` exits 1 if point 29 misses its acceptance (mean |dy| <= 2 px, maximum <= 4 px). Tested with synthetic data where the right vertices are known.

## On the server: `tools/server_run.sh`

The definitive runs (golden run, real exports, landmark fit) happen on the server, from a clone of this repository (Gitea). One script does them, with guards
against stepping on whatever else the machine is doing (RAM available, card in use, memory cap on the containers):

```bash
git clone https://github.com/privadosIA/musetalk.git && cd musetalk
bash tools/server_run.sh preflight      # changes nothing: image, weights, RAM, cards
bash tools/server_run.sh golden-cpu     # tests/fixtures/cpu-fp32
bash tools/server_run.sh golden-gpu     # tests/fixtures/cuda-fp16 (LIPSYNC_GPU=n to pick the card)
bash tools/server_run.sh export         # $MUSETALK_MODELS (default ~/musetalk-models/onnx, never inside the repository)
bash tools/server_run.sh fit            # tools/landmark_map.json; exit 1 if point 29 misses its acceptance
```

It commits nothing. When it ends: `git status`, `MUSETALK_MODELS=<folder> dotnet test`, then commit `tests/fixtures/` and `tools/landmark_map.json`. `FORCE=1` skips the
busy guard and `DRY_RUN=1` prints the commands. Details of each step below.

## Golden run (on the server, once)

Needs the study's image and weights (`bash scripts/study-lipsync/musetalk/run.sh` in Veritmo builds the image and fetches `$LIPSYNC_WEIGHTS/musetalk` the first time).
After cloning this repository from Gitea and putting the approved fixture clip in `tests/fixtures/` (`clip.mp4`, `voice.wav`):

```bash
W=${LIPSYNC_WEIGHTS:-$HOME/.cache/veritmo-lipsync}/musetalk
IMG=veritmo-study/lipsync-musetalk:1
# fp32 on the CPU (the reference for the fp32 parity tests)
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e CUDA_VISIBLE_DEVICES= -v $W:/weights -v $PWD:/work --entrypoint python $IMG \
  /work/tools/golden_run.py --clip /work/tests/fixtures/clip.mp4 --audio /work/tests/fixtures/voice.wav --out /work/tests/fixtures/cpu-fp32 --device cpu
# fp16 on CUDA (the reference for the fp16 tests; fewer stages)
docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -v $W:/weights -v $PWD:/work --entrypoint python $IMG \
  /work/tools/golden_run.py --clip /work/tests/fixtures/clip.mp4 --audio /work/tests/fixtures/voice.wav --out /work/tests/fixtures/cuda-fp16 --device cuda --fp16 --minimal
```

The script reproduces `scripts/inference.py` of the pinned commit with the original's own functions and stops if its re-statements (the box rule, the latents, the
blend mask) do not equal the original's results. The original draws its latents at random; the run seeds torch (`--seed 0`) and also records the mean and the
standard deviation. Its fixtures stay under 30 MB in total (`--max-mb` per run, 16 by default): the per-frame images and tensors keep every 5th frame and always the last
(`--frame-step 5`; `frame_indices.npy` says which, see `tests/fixtures/MANIFEST.md`), while the run itself goes over every frame.

Run on the server on 2026-12-10: the CPU run is deterministic (a second run gives the same hashes); the CUDA fp16 run is not byte-reproducible, so tests against it need a tolerance.

## The owner's viewing of the verses: `tools/compare_verses.sh`

Task 6.2. For each verse of the study it re-syncs the clip with the port (`musetalk lipsync`), lays it side by side with the input clip and with the Python original's output, the verse's voice on
it, and writes a strip of one frame a second to look at first. It also checks the one thing that must hold, that the output has the input's frames and duration, and prints the seconds of work.
It judges nothing: the viewing is the owner's (flicker, seams at the mouth, the lips' colour, the held note of verse 2).

```bash
bash tools/compare_verses.sh --out <folder> --models <dir> \
  --verse verse1 <verse1-clip.mp4> <verse1-vocals.wav> <python-output-verse1.mp4> \
  --verse verse2 <verse2-clip.mp4> <verse2-vocals.wav> <python-output-verse2.mp4> [--precision fp16] [--device auto|cuda|cpu] [--dry-run]
```

`--dry-run` prints every command and runs nothing. The study's inputs and the Python outputs are not in this repository or on the build machine; the owner passes their paths.

