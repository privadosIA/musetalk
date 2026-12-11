#!/usr/bin/env bash
# tools/server_run.sh: the definitive runs of MuseTalk.Net that need the server (golden run, real ONNX exports, landmark fit).
#
#   bash tools/server_run.sh preflight        what is there and whether the machine is free (changes nothing)
#   bash tools/server_run.sh golden-cpu       the original MuseTalk, fp32 on the CPU  -> tests/fixtures/cpu-fp32
#   bash tools/server_run.sh golden-gpu       the original MuseTalk, fp16 on CUDA     -> tests/fixtures/cuda-fp16
#   bash tools/server_run.sh export           UNet, VAE, whisper (fp32 and fp16) and the face models -> $MUSETALK_MODELS
#   bash tools/server_run.sh fit              the landmark mapping (needs golden-cpu)  -> tools/landmark_map.json
#   bash tools/server_run.sh all              preflight, golden-cpu, golden-gpu, export, fit, in that order
#
# Run it from a clone of this repository (from Gitea). Nothing is downloaded except the pinned Python packages and the MediaPipe bundle, and
# nothing is committed or pushed: when it ends, look at `git status`, run the tests and commit the fixtures yourself.
#
# Environment (all optional):
#   LIPSYNC_WEIGHTS  weights of Veritmo's study (default ~/.cache/veritmo-lipsync); the MuseTalk ones are in $LIPSYNC_WEIGHTS/musetalk
#   MUSETALK_IMAGE   the study's container (default veritmo-study/lipsync-musetalk:1)
#   MUSETALK_MODELS  where the .onnx files go, never inside the repository (default ~/musetalk-models/onnx)
#   LIPSYNC_MEMORY   memory cap of the containers (default 24g): the study had to switch the server off once for an uncapped run
#   LIPSYNC_GPU      the card for golden-gpu (default 0)
#   VERITMO_DOCKER   docker or a compatible CLI (default docker)
#   FORCE=1          go on although the machine looks busy (the busy check is only a guard, it is not a lock)
#   DRY_RUN=1        print the commands instead of running them
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
DOCKER="${VERITMO_DOCKER:-docker}"
IMAGE="${MUSETALK_IMAGE:-veritmo-study/lipsync-musetalk:1}"
WEIGHTS="${LIPSYNC_WEIGHTS:-$HOME/.cache/veritmo-lipsync}/musetalk"
MODELS_OUT="${MUSETALK_MODELS:-$HOME/musetalk-models/onnx}"
MEMORY="${LIPSYNC_MEMORY:-24g}"
GPU="${LIPSYNC_GPU:-0}"
VENVS="${HOME}/.cache/musetalk-tools"
TASK_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
TASK_SHA256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
MIN_FREE_RAM_GB=20       # the real UNet export holds the model several times over
MAX_GPU_USED_MIB=1500    # above this the card is somebody else's

say() { echo "[musetalk] $*" >&2; }
die() { echo "[musetalk] ✗ $*" >&2; exit 1; }
run() { if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "+ $*" >&2; else "$@"; fi; }

# ------------------------------------------------------------------------------------------------------------- checks
free_ram_gb() {
    if [[ -r /proc/meminfo ]]; then awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; else echo 9999; fi
}

gpu_report() { # prints "index used total" lines, nothing if there is no nvidia-smi
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | tr ',' ' '
}

guard_busy() { # $1: "gpu" to check the card too
    local free; free="$(free_ram_gb)"
    if (( free < MIN_FREE_RAM_GB )); then
        [[ "${FORCE:-0}" == 1 ]] || die "only ${free} GB of RAM available (need ${MIN_FREE_RAM_GB}); the server looks busy. FORCE=1 to go on anyway."
        say "warning: only ${free} GB of RAM available, going on because FORCE=1"
    fi
    if [[ "${1:-}" == gpu ]]; then
        local used; used="$(gpu_report | awk -v g="$GPU" '$1==g {print $2}')"
        [[ -n "$used" ]] || die "no CUDA card $GPU found (nvidia-smi)"
        if (( used > MAX_GPU_USED_MIB )); then
            [[ "${FORCE:-0}" == 1 ]] || die "card $GPU has ${used} MiB in use: it looks busy. Another card with LIPSYNC_GPU=n, or FORCE=1."
            say "warning: card $GPU has ${used} MiB in use, going on because FORCE=1"
        fi
    fi
}

need_weights() {
    local missing=()
    for f in models/musetalkV15/unet.pth models/musetalkV15/musetalk.json models/sd-vae/diffusion_pytorch_model.bin models/whisper/pytorch_model.bin \
             models/dwpose/dw-ll_ucoco_384.pth models/face-parse-bisent/79999_iter.pth torch/hub/checkpoints/s3fd-619a316812.pth; do
        [[ -f "$WEIGHTS/$f" ]] || missing+=("$f")
    done
    if (( ${#missing[@]} )); then
        die "missing in $WEIGHTS: ${missing[*]}. Veritmo's  bash scripts/study-lipsync/musetalk/run.sh  builds the image and fetches them the first time."
    fi
}

need_fixture() {
    [[ -f "$REPO/tests/fixtures/clip.mp4" && -f "$REPO/tests/fixtures/voice.wav" ]] || die "tests/fixtures/clip.mp4 and voice.wav are not here: is this a clone of the repository?"
}

in_repo() { # the output of a model export must never be inside the repository
    local real; mkdir -p "$1"; real="$(cd "$1" && pwd -P)"
    case "$real/" in "$REPO/"*) die "$1 is inside the repository: the .onnx files are never kept in it" ;; esac
}

venv() { # $1: torch | face -> prints the python of that environment, creating it if needed
    local dir="$VENVS/venv-$1"
    if [[ ! -x "$dir/bin/python" ]]; then
        say "creating the $1 environment in $dir (pinned packages, needs the network)"
        run python3.11 -m venv "$dir" || die "python3.11 is needed for the tools environments"
        run "$dir/bin/pip" install --quiet --upgrade pip
        run "$dir/bin/pip" install --quiet -r "$REPO/tools/requirements-$1.txt"
    fi
    echo "$dir/bin/python"
}

# -------------------------------------------------------------------------------------------------------------- steps
preflight() {
    say "repository: $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout'))"
    command -v "$DOCKER" >/dev/null 2>&1 && say "docker: $DOCKER" || say "✗ $DOCKER is not installed"
    if command -v "$DOCKER" >/dev/null 2>&1; then
        "$DOCKER" image inspect "$IMAGE" >/dev/null 2>&1 && say "image: $IMAGE" || say "✗ image $IMAGE is not built (Veritmo's scripts/study-lipsync/musetalk/run.sh builds it)"
    fi
    say "weights: $WEIGHTS"
    for f in models/musetalkV15/unet.pth models/sd-vae/diffusion_pytorch_model.bin models/whisper/pytorch_model.bin models/dwpose/dw-ll_ucoco_384.pth \
             models/face-parse-bisent/79999_iter.pth torch/hub/checkpoints/s3fd-619a316812.pth; do
        [[ -f "$WEIGHTS/$f" ]] && say "  ok  $f" || say "  ✗   $f"
    done
    say "fixture clip: $([[ -f "$REPO/tests/fixtures/clip.mp4" ]] && echo present || echo '✗ missing')"
    say "RAM available: $(free_ram_gb) GB (the real exports need ${MIN_FREE_RAM_GB})"
    if [[ -n "$(gpu_report)" ]]; then
        gpu_report | while read -r i used total; do say "GPU $i: ${used}/${total} MiB in use"; done
    else
        say "no nvidia-smi: golden-gpu cannot run here"
    fi
    say "models go to: $MODELS_OUT"
    say "who is running things: $(pgrep -fa 'docker run|python' 2>/dev/null | grep -v pgrep | wc -l) docker/python processes (look before you start)"
}

golden() { # $1: cpu | gpu
    need_fixture; need_weights; guard_busy "$([[ "$1" == gpu ]] && echo gpu || echo cpu)"
    "$DOCKER" image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE is not built"
    local out args=() env=() gpus=()
    if [[ "$1" == cpu ]]; then
        out=tests/fixtures/cpu-fp32; args=(--device cpu); env=(-e CUDA_VISIBLE_DEVICES=)
    else
        out=tests/fixtures/cuda-fp16; args=(--device cuda --fp16 --minimal); gpus=(--gpus "device=$GPU")
    fi
    say "golden run ($1) -> $out, memory cap $MEMORY"
    run "$DOCKER" run --rm --memory "$MEMORY" "${gpus[@]}" --user "$(id -u):$(id -g)" -e HOME=/tmp "${env[@]}" \
        -v "$WEIGHTS:/weights" -v "$REPO:/work" --entrypoint python "$IMAGE" /work/tools/golden_run.py \
        --clip /work/tests/fixtures/clip.mp4 --audio /work/tests/fixtures/voice.wav --out "/work/$out" "${args[@]}"
    say "done: $out (see its manifest.json; the size must stay under 30 MB in total)"
}

export_models() {
    need_weights; guard_busy cpu; in_repo "$MODELS_OUT"
    local py_torch py_face task="$VENVS/face_landmarker.task"
    py_torch="$(venv torch)"; py_face="$(venv face)"
    say "exporting vae, whisper and the UNet (fp32 and fp16) from $WEIGHTS/models -> $MODELS_OUT"
    run "$py_torch" "$REPO/tools/export_onnx.py" --only vae,whisper,unet --weights "$WEIGHTS/models" --out "$MODELS_OUT"
    if [[ ! -f "$task" ]]; then
        say "downloading MediaPipe's face_landmarker.task (pinned by SHA-256)"
        run mkdir -p "$VENVS"; run curl -fsSL -o "$task" "$TASK_URL"
    fi
    if [[ "${DRY_RUN:-0}" != 1 ]]; then
        local got; got="$(sha256sum "$task" 2>/dev/null | cut -d' ' -f1 || shasum -a 256 "$task" | cut -d' ' -f1)"
        [[ "$got" == "$TASK_SHA256" ]] || die "face_landmarker.task has SHA-256 $got, expected $TASK_SHA256: it changed, stop and tell the owner"
    fi
    say "exporting the face models"
    run "$py_face" "$REPO/tools/export_onnx.py" --only face --face-task "$task" --out "$MODELS_OUT"
    say "done: $MODELS_OUT (models.json lists every file with its SHA-256). Run the C# tests with MUSETALK_MODELS=$MODELS_OUT"
}

fit() {
    [[ -f "$REPO/tests/fixtures/cpu-fp32/landmarks68.npy" ]] || die "run golden-cpu first (tests/fixtures/cpu-fp32/landmarks68.npy is the original's)"
    [[ -f "$REPO/tests/fixtures/landmarks478.npy" ]] || die "tests/fixtures/landmarks478.npy is missing"
    say "fitting the landmark mapping (design D1.3); exit status 1 means point 29 misses its acceptance"
    run "$(venv face)" "$REPO/tools/fit_landmark_map.py" --original "$REPO/tests/fixtures/cpu-fp32/landmarks68.npy" \
        --mediapipe "$REPO/tests/fixtures/landmarks478.npy" --out "$REPO/tools/landmark_map.json"
}

case "${1:-}" in
    preflight) preflight ;;
    golden-cpu) golden cpu ;;
    golden-gpu) golden gpu ;;
    export) export_models ;;
    fit) fit ;;
    all) preflight; golden cpu; golden gpu; export_models; fit
         say "finished. Next: git status, dotnet test with MUSETALK_MODELS=$MODELS_OUT, then commit the fixtures and tools/landmark_map.json" ;;
    *) sed -n '2,/^set /p' "$0" | grep '^#' | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
