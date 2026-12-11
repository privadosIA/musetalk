# MuseTalk.Net

> Part of [Veritmo](https://veritmo.xuxo.net/), where it re-syncs the lips of the artist in a music video; examples of what the whole project makes are on its public page (es/en).

C# port (.NET 10 + ONNX Runtime) of [MuseTalk 1.5](https://github.com/TMElyralab/MuseTalk): it re-syncs the mouth of a video clip with an audio track (the voice of those same seconds). [Veritmo](https://github.com/privadosIA/veritmo) uses it on the shots of a music video where the artist sings.

Status: **the port is complete, measured against the original and approved by the owner on the study's two verses (2026-12-11); the change `port-musetalk` is archived.** On an RTX 4070 a 5 s verse takes 12.5 s (the Python original 64.0 s); the 8 GB RTX 5060 was not measured and the Mac mini is not a target. Every stage is compared with the original (see [Parity with the original](#parity-with-the-original)); the CLI (`lipsync`, `check`), the HTTP service and the device choice work.

- No Python at run time: Python lives only in `tools/`, once, to export the models to ONNX and to make the reference fixtures (the "golden run").
- ONNX Runtime with CUDA (NVIDIA), DirectML (Windows), CoreML (macOS) or CPU, chosen at start. One self-contained binary per platform, all on `net10.0`. **Tried so far: the CPU and CUDA on Linux** (an RTX 4070: a 2 s clip in 7 s in fp32 and 5.6 s in fp16, against 79 s on the CPU). **CoreML on an Apple M4 with 16 GB works only in fp16 and is no faster than the CPU** (the 2 s clip takes about 216 s; fp32 runs out of memory), so on a Mac use `--device cpu --precision fp16` or expect that. DirectML is wired the same way and has not been run yet: if the one you ask for does not load, the program falls back to the CPU and says so.
- Every stage is compared with the original (numerical parity) before it is accepted: intermediate tensors at cosine similarity >= 0.999, final frames by PSNR in the mouth region.
- Weights and `.onnx` files are never in the repository. The licence of each third-party model (and of its training data) is read and written in [THIRD_PARTY.md](THIRD_PARTY.md) before the model is used.

## Use

```bash
export MUSETALK_MODELS=<folder with the .onnx files and models.json>
musetalk check                                    # models present, size and SHA-256 against models.json, ffmpeg, device
musetalk lipsync --video piece.mp4 --audio vocals.wav --out synced.mp4
```

The output has the input's frames, rate, size and duration, in H.264 (yuv420p), **without audio**: mux the track afterwards. The clip needs even width and height. The audio can be any file ffmpeg reads (WAV is read directly); if its length differs from the video's the end of the longer one is dropped or the video's end is silent, and the log says so. A frame where no face is found follows the face of the last frame that had one, for at most `--face-hold` consecutive frames (12 by default, about half a second), and the log says which frames did; past that the frames are written as they came, and a clip with no face at all is an error and leaves no file. Following the previous face is a deliberate difference from the Python original, which writes every frame without a face as it came: `--face-hold 0` gives that behaviour back.

| Option | Meaning |
|---|---|
| `--device auto\|cuda\|directml\|coreml\|cpu` | `auto` (default) takes the first of CUDA, DirectML that loads, else the CPU; it never picks CoreML, which on an M4 with 16 GB is no faster than the CPU and in fp32 gets the process killed for memory, so it is used only when asked for by name (and then with `--precision fp16 --batch 4`). A named device that does not load falls back to the CPU, and the log (and `/health`) says so. The build carries one provider: `dotnet build -p:OrtProvider=cuda\|directml\|coreml\|cpu`. |
| `--device-id <n>` | Which GPU for CUDA or DirectML (default 0). |
| `--precision fp32\|fp16` | Which export of the three big networks to load (default fp32). |
| `--face-detector full\|short` | Which BlazeFace finds the face: `full` (default, the full range one) or `short` (the short range one, which missed most medium shots of stylised video: see Parity). `/health` says which is loaded. |
| `--face-hold <n>` | Frames with no face found that follow the previous frame's face before the frames pass untouched (default 12; 0 turns it off). |
| `--lip-color <0..1>` | How far the lips are matched to the clip's colour; 0 is off (default 1). |
| `--bbox-shift <px>` | MuseTalk's `bbox_shift`, the face box's upper edge (default 0). |
| `--batch <n>` | Frames per UNet run (default 8). |

**CUDA.** `dotnet publish src/MuseTalk.Cli -p:OrtProvider=cuda -p:RuntimeIdentifier=linux-x64` (or `-p:PublishProfile=linux-x64`) puts NVIDIA's runtime (cuDNN 9, CUDA 13's cudart, cuBLAS, cuRAND) in `cuda-runtime/` beside the executable, downloaded from NVIDIA's own archives and checked against `tools/cuda-runtime.tsv` (about 1.8 GB the first time, cached in `~/.cache/musetalk-cuda`), so the machine needs only the NVIDIA driver, like the other C# ports of the family. The licences of those files are in [THIRD_PARTY.md](THIRD_PARTY.md) and travel in `cuda-runtime/licenses/`. `-p:BundleCudaRuntime=false` leaves them out, for a machine that has CUDA 13 and cuDNN 9 installed. Bundling is Linux only for now; on Windows install CUDA 13 and cuDNN 9, or use DirectML.

The service (`musetalk-service`, listening on `127.0.0.1:5090` unless `--urls` says otherwise, since it takes paths of files on its own machine) answers `GET /health` (status, device and any fallback, models loaded or missing, whether a job runs) and `POST /lipsync` with `{"video": "/abs/in.mp4", "audio": "/abs/vocals.wav", "out": "/abs/out.mp4", "bbox_shift": 0, "batch": 8, "color_match": 1, "face_hold": 12}`; it answers when the job is done, with the frames and the time spent in each stage. One job runs at a time: a second request gets 409 and the first is not disturbed. Errors are `{"error": "..."}` naming the file or the field (400 the request, 422 a clip that cannot be processed, 503 models missing).

## Models

The `.onnx` files are not in the repository (and no weights are): `tools/export_onnx.py` makes them once from the pinned revisions listed in [tools/README.md](tools/README.md) (about 4 GB of downloads and a minute of work) and writes `models.json` beside them, with the size and SHA-256 of each file. `musetalk check` compares the folder with it. Point the program at the folder with `--models <dir>` or `MUSETALK_MODELS`.

| Files | Size | Used for |
|---|---|---|
| `face_detector_full_range.onnx` (default), `face_detector.onnx` (`--face-detector short`), `face_landmarker.onnx` | 2 + 1 + 5 MB | BlazeFace (full or short range) and MediaPipe's Face Landmarker (478 points): where the face is; only the detector chosen is needed |
| `whisper_tiny_encoder.{fp32,fp16}.onnx` | 32 / 16 MB | the audio features |
| `vae_encoder.{fp32,fp16}.onnx`, `vae_decoder.{fp32,fp16}.onnx` | 131 + 189 / 66 + 95 MB | the face to latents and back |
| `unet.{fp32,fp16}.onnx` + `.onnx.data` | 3.3 GB / 1.6 GB | MuseTalk 1.5's single-step UNet |

`--precision fp32` (default) or `fp16` picks which of the three big networks to load; the face models have one precision. The licence of each model, and of its training data, is in [THIRD_PARTY.md](THIRD_PARTY.md). Two components of the original are replaced for licensing reasons: DWPose (COCO-WholeBody is non-commercial) by the MediaPipe landmarks with a box rule fitted to the original's, and BiSeNet's face parser (CelebAMask-HQ is non-commercial) by a mask drawn from the landmarks. The replacements are measured against the original below.

## Build and test

```bash
dotnet build
dotnet test                                   # tests that need models or fixtures are skipped when they are not there
MUSETALK_MODELS=<folder with the .onnx files> dotnet test   # [RequiresModels] parity tests
```

The reference fixtures are in `tests/fixtures/` (small, committed). The `.onnx` files are made with `tools/export_onnx.py` and are kept outside the repository; see [tools/README.md](tools/README.md) for the pinned environments, the export, the golden run and `tools/server_run.sh`.

## Parity with the original

The reference is a run of the original MuseTalk 1.5 on a 2 s clip (50 frames, 25 fps) in the container of the study, kept in `tests/fixtures/` (see its `MANIFEST.md`). Each stage of the port is compared with it; these are the numbers the tests assert on (`MUSETALK_MODELS=<dir> dotnet test` runs them, and they are skipped without models):

| Stage | Measure | Result |
|---|---|---|
| Log-mel | cosine, max abs, on the original's 16 kHz signal | 1.00000000, 2.6e-5 |
| Whisper encoder | cosine, worst frame | 1.00000000 |
| Per-frame audio windows | max abs difference | 0 (25 fps and the 30 fps subset) |
| Whole audio chain from the 44.1 kHz stem (own resampler) | cosine overall (worst frame) | 0.999595 (0.999049) |
| Face box (68 points of the original in, box rule) | boxes equal | 50 of 50 |
| 256x256 crop | worst PSNR (largest difference) | 62.9 dB on x86-64 (1 level) |
| Face box from the MediaPipe replacement landmarks | mean (max) distance per edge, px | 0.78 to 1.60 (2 to 4) (0.74 to 1.58 (1 to 3) with the full range detector, the default) |
| Face found on stylised video (the Veritmo spike's music video, 280 frames; faces of 60 px or more of 416: 236 frames), `tools/detection_rate.py` | frames with a face the Face Landmarker accepts | full range 222 (94 %), short range 41 (17 %), at any detector score from 0.1 to 0.5 |
| VAE encoder, fp32 (fp16) | worst cosine | 1.00000000 (0.99998989) |
| VAE decoder, fp32 (fp16) | worst PSNR | 82.6 dB (63.2 dB) |
| UNet, fp32 (fp16) | worst cosine | 1.00000000 (0.99999954) |
| Paste back with the original's face, box and mask | PSNR where the mask reaches, largest difference | 58.4 dB, 1 level |
| Landmark mask against the original's mask | mean IoU | 0.895 |
| Whole chain from the stem, replacements in, against the original's final frames | PSNR where the mask reaches, mean (worst) | 41.1 dB (38.3 dB), the target was 30 |
| Lip colour, strength 1 | distance of the lips' mean Lab to the clip's, a* | 0.00 (5.86 without it) |

Taking the mean of the latents instead of the original's random sample costs little: 54.5 dB with the original's boxes and mask. The fp16 figures come from the fp16 models run on the CPU. On arm64 the crop test's bar is 47 dB because OpenCV itself is 48.3 dB from the x86-64 references there. The figures are measured on one face (the fixture's), at 896x896: the landmark mask's three numbers were fitted on it, so another face may differ; the owner's viewing of the study's verses (task 6.2) is what judges that.

## Structure

| Path | What |
|---|---|
| `src/MuseTalk.Core` | The library: audio (WAV, resampler, log-mel, Whisper windows), video (ffmpeg in and out), face (BlazeFace, Face Landmarker, box and crop), latents (VAE, UNet), blend (paste-back, landmark mask, lip colour), pipeline (the whole run, model check, device choice). |
| `src/MuseTalk.Cli`, `src/MuseTalk.Service` | The command line (`musetalk`) and the HTTP service. |
| `tests/MuseTalk.Tests` | xUnit tests; the parity tests read `tests/fixtures/` and `MUSETALK_MODELS`. |
| `tools/` | Python for development only: ONNX export, golden run, landmark mapping. |
| `third_party/` | The upstream MIT licence and the pinned upstream revision. |

## Related repositories

Follows `MuseTalk`, the original. Used by `veritmo`, which runs it for the shots where the artist sings.

| Repository | What it is | Licence |
|---|---|---|
| [`veritmo`](https://github.com/privadosIA/veritmo) | The server: the HTTP API and its contract, the pipelines (video, images, music, 3D), the run history and the services it starts. | Apache-2.0 |
| [`dashboards-labs`](https://github.com/privadosIA/dashboards-labs) | The dashboards (Angular) that talk to the server through its OpenAPI contract. | Apache-2.0 |
| [`forms-lib`](https://github.com/privadosIA/forms-lib) | `@core/dynamic-forms`, the Angular library that draws forms and tables from JSON. | Apache-2.0 |
| [`heartmula`](https://github.com/privadosIA/heartmula) | C# (.NET 10 + TorchSharp) port of [heartlib](https://github.com/HeartMuLa/heartlib): the HeartMuLa song generator, run by the server as a service. | Apache-2.0 |
| [`DiffRhythm2`](https://github.com/privadosIA/DiffRhythm2) | C# port of [DiffRhythm2](https://github.com/ASLP-lab/DiffRhythm2): a diffusion model that writes a whole song. | Apache-2.0 |
| [`lion-clap`](https://github.com/privadosIA/lion-clap) | C# port of [LAION-CLAP](https://github.com/LAION-AI/CLAP): audio and text embeddings, used to recognise songs. | Apache-2.0 |
| [`musicgen-core`](https://github.com/privadosIA/musicgen-core) | The TorchSharp building blocks shared by the five ports. | Apache-2.0 |
| [`musetalk`](https://github.com/privadosIA/musetalk) (this repository) | C# (.NET 10 + ONNX Runtime) port of [MuseTalk 1.5](https://github.com/TMElyralab/MuseTalk): lip re-sync of a clip with a voice track, run by the server. | Apache-2.0 (MuseTalk is MIT) |
| [`triposr`](https://github.com/privadosIA/triposr) | C# port of [TripoSR](https://github.com/VAST-AI-Research/TripoSR): one picture in, one 3D model (`.glb`) out. | Apache-2.0 |
| [`stable-fast-3d`](https://github.com/privadosIA/stable-fast-3d) | C# port of [Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d): one picture in, one textured 3D model (`.glb`) out. | **Stability AI Community License — not Apache-2.0**: free for research and non-commercial use and under US$1M of yearly revenue (register with Stability AI), a commercial licence above |

The links are to the public copies of these repositories. The third-party tools, models and libraries they build on, with their licenses, are listed in [THIRD_PARTY.md](https://github.com/privadosIA/veritmo/blob/main/THIRD_PARTY.md).

## License

Apache-2.0 (see [LICENSE](LICENSE)). MuseTalk is MIT; its notice is kept in [NOTICE](NOTICE) and `third_party/`.

This licence covers the code of this repository. The model weights (the MuseTalk UNet, the VAE, Whisper, the MediaPipe face models) are not here: they are downloaded or exported from their publishers and keep their own licences, listed in [THIRD_PARTY.md](THIRD_PARTY.md). The UNet's training data (HDTF) carries a remark that the owner has accepted as a risk, noted there.

## Maintenance

Maintained by one person in their free time: issues and pull requests are welcome, with no promised response time. See [CONTRIBUTING.md](CONTRIBUTING.md) and, for vulnerabilities, [SECURITY.md](SECURITY.md).
