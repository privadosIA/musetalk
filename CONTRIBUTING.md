# Contributing to musetalk

## Maintenance

This repository is maintained by one person in their free time. Issues and pull requests are welcome and are read, but there is no promised response time, and some will not be answered. A repository that has not changed for a long time is not abandoned: it is finished or waiting.

## Issues

- Search the existing issues first, and open one issue per problem.
- Say the version (the commit), the operating system, the execution provider (CUDA, DirectML, CoreML or CPU) and the graphics card and its memory when it matters, the exact command or request, and the log.
- A problem that cannot be repeated is closed after a reasonable wait.

## Pull requests

- Keep them small and about one thing. For anything big (a new stage, a new endpoint, a rewrite) open an issue first, so the work is not lost.
- The tests must pass: `dotnet build` and `dotnet test`. A change that touches a model also needs its parity tests (the ones marked `[RequiresModels]`, run with `MUSETALK_MODELS`) to pass against the reference fixtures; the numbers go in the pull request.
- Code, comments, documentation and OpenSpec artifacts are in English.
- No formatting-only changes in files you are not touching.
- By sending a pull request you agree that your work is under the licence of this repository (Apache-2.0). There is no CLA.

## What is probably not accepted

- Python at run time. Python lives in `tools/` only, with pinned versions, to export the models and to make the reference fixtures.
- libtorch or TorchSharp: the engine is ONNX Runtime.
- Model weights or `.onnx` files in the repository.
- A third-party model whose licence (or whose training data's licence) forbids sharing or commercial use, or whose licence has not been read and written in [THIRD_PARTY.md](THIRD_PARTY.md).
- Dependencies on paid services.
- Anything that sends the user's data out without being asked for (the software is local on purpose).

## Conduct

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Security

Do not report a vulnerability in a public issue: see [SECURITY.md](SECURITY.md).
