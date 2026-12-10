# MuseTalk.Net

> Part of [Veritmo](https://veritmo.xuxo.net/), where it re-syncs the lips of the artist in a music video; examples of what the whole project makes are on its public page (es/en).

C# port (.NET 10 + ONNX Runtime) of [MuseTalk 1.5](https://github.com/TMElyralab/MuseTalk): it re-syncs the mouth of a video clip with an audio track (the voice of those same seconds). [Veritmo](https://github.com/privadosIA/veritmo) uses it on the shots of a music video where the artist sings.

Status: **work in progress**. Done and tested against the reference: reading the WAV, the log-mel and Whisper-tiny encoder with MuseTalk's per-frame audio window, and the face stage (BlazeFace + Face Landmarker in C#). The face box and crop, the latents and UNet, the blend and the CLI/service come next. The plan is in `openspec/changes/port-musetalk/` (proposal, design, spec and tasks).

- No Python at run time: Python lives only in `tools/`, once, to export the models to ONNX and to make the reference fixtures (the "golden run").
- ONNX Runtime with CUDA (NVIDIA), DirectML (Windows), CoreML (macOS) or CPU, chosen at start. One self-contained binary per platform, all on `net10.0`.
- Every stage is compared with the original (numerical parity) before it is accepted: intermediate tensors at cosine similarity >= 0.999, final frames by PSNR in the mouth region.
- Weights and `.onnx` files are never in the repository. The licence of each third-party model (and of its training data) is read and written in [THIRD_PARTY.md](THIRD_PARTY.md) before the model is used.

## Build and test

```bash
dotnet build
dotnet test                                   # tests that need models or fixtures are skipped when they are not there
MUSETALK_MODELS=<folder with the .onnx files> dotnet test   # [RequiresModels] parity tests
```

The reference fixtures are in `tests/fixtures/` (small, committed). The `.onnx` files are made with `tools/export_onnx.py` and are kept outside the repository; see [tools/README.md](tools/README.md) for the pinned environments, the export, the golden run and `tools/server_run.sh`.

## Structure

| Path | What |
|---|---|
| `src/MuseTalk.Core` | The library: audio (WAV, resampler, log-mel, Whisper windows), video (ffmpeg), face (BlazeFace, Face Landmarker). |
| `src/MuseTalk.Cli`, `src/MuseTalk.Service` | The command line and the HTTP service (placeholders until the pipeline is complete). |
| `tests/MuseTalk.Tests` | xUnit tests; the parity tests read `tests/fixtures/` and `MUSETALK_MODELS`. |
| `tools/` | Python for development only: ONNX export, golden run, landmark mapping. |
| `third_party/` | The upstream MIT licence and the pinned upstream revision. |
| `openspec/` | The change in progress and its specs. |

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
