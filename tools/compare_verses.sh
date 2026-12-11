#!/usr/bin/env bash
# Task 6.2 (the owner's viewing): re-syncs each verse of the study with this port and lays it side by side with the input clip and with the Python original's output,
# with the voice on, so that the same moments can be watched in the three. Nothing here is automatic judgement: it makes the material for the eyes, and checks the one thing
# that must hold, that the port's output has the input's frames and duration.
#
#   tools/compare_verses.sh --out <folder> --verse <name> <clip.mp4> <vocals.wav> <python-output.mp4> [--verse ...] \
#       [--models <dir>] [--precision fp32|fp16] [--device auto|cuda|cpu|...] [--musetalk "<command>"] [--dry-run]
#
# For each verse, in <folder>:
#   <name>.port.mp4          the port's output (video only, as the program writes it)
#   <name>.side-by-side.mp4  input | Python original | port, the verse's voice on it (H.264 + AAC); the three panels are scaled to the input's height
#   <name>.strip.png         one frame a second of the side-by-side, to look at before opening the video
# and a table at the end with frames, duration and the seconds of work. Needs ffmpeg and ffprobe, and the models (see README.md).
# --musetalk is the command that runs the program (default: dotnet run --project src/MuseTalk.Cli -c Release --); a published binary works too.
# --dry-run prints what it would do and runs nothing.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out=""; precision="fp32"; device="auto"; models="${MUSETALK_MODELS:-}"; dry=0
musetalk="dotnet run --project $repo/src/MuseTalk.Cli -c Release --"
names=(); clips=(); audios=(); pythons=()

while [ $# -gt 0 ]; do
  case "$1" in
    --out) out="$2"; shift 2 ;;
    --verse) [ $# -ge 5 ] || { echo "--verse needs <name> <clip.mp4> <vocals.wav> <python-output.mp4>" >&2; exit 2; }
             names+=("$2"); clips+=("$3"); audios+=("$4"); pythons+=("$5"); shift 5 ;;
    --models) models="$2"; shift 2 ;;
    --precision) precision="$2"; shift 2 ;;
    --device) device="$2"; shift 2 ;;
    --musetalk) musetalk="$2"; shift 2 ;;
    --dry-run) dry=1; shift ;;
    -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option '$1' (try --help)" >&2; exit 2 ;;
  esac
done
[ -n "$out" ] || { echo "--out <folder> is required" >&2; exit 2; }
[ "${#names[@]}" -gt 0 ] || { echo "at least one --verse is required" >&2; exit 2; }
[ -n "$models" ] || { echo "no models: pass --models <dir> or set MUSETALK_MODELS" >&2; exit 2; }

run() { if [ "$dry" = 1 ]; then echo "+ $*"; else "$@"; fi; }
frames() { ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$1"; }
seconds() { ffprobe -v error -select_streams v:0 -show_entries stream=duration -of csv=p=0 "$1"; }   # the video stream's, not the container's (a longer audio track makes the container longer)

if [ "$dry" = 0 ]; then
  for i in "${!names[@]}"; do
    for f in "${clips[$i]}" "${audios[$i]}" "${pythons[$i]}"; do [ -f "$f" ] || { echo "${names[$i]}: file not found: $f" >&2; exit 1; }; done
  done
  mkdir -p "$out"
fi

rows=()
for i in "${!names[@]}"; do
  name="${names[$i]}"; clip="${clips[$i]}"; audio="${audios[$i]}"; python="${pythons[$i]}"
  port="$out/$name.port.mp4"; side="$out/$name.side-by-side.mp4"; strip="$out/$name.strip.png"
  echo "== $name"

  start=$(date +%s.%N)
  # $musetalk is a command line on purpose, so that it may be several words
  # shellcheck disable=SC2086
  run $musetalk lipsync --video "$clip" --audio "$audio" --out "$port" --models "$models" --precision "$precision" --device "$device" --quiet
  work=$(awk -v a="$start" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')

  # input | Python original | port, each scaled to the input's height, with the verse's voice
  height=$( [ "$dry" = 1 ] && echo 0 || ffprobe -v error -select_streams v:0 -show_entries stream=height -of csv=p=0 "$clip")
  run ffmpeg -v error -y -i "$clip" -i "$python" -i "$port" -i "$audio" \
    -filter_complex "[0:v]scale=-2:${height}[a];[1:v]scale=-2:${height}[b];[2:v]scale=-2:${height}[c];[a][b][c]hstack=inputs=3[v]" \
    -map "[v]" -map 3:a -c:v libx264 -pix_fmt yuv420p -crf 18 -c:a aac -shortest "$side"
  run ffmpeg -v error -y -i "$side" -vf "fps=1,scale=1440:-1,tile=1x5" -frames:v 1 "$strip"

  if [ "$dry" = 0 ]; then
    fi_=$(frames "$clip"); fo=$(frames "$port"); di=$(seconds "$clip"); do_=$(seconds "$port")
    ok=$([ "$fi_" = "$fo" ] && awk -v a="$di" -v b="$do_" 'BEGIN{exit !(a-b<0.001 && b-a<0.001)}' && echo "same" || echo "DIFFERENT")
    rows+=("$name|$fi_|$fo|$di|$do_|$ok|$work")
  fi
done

if [ "$dry" = 0 ]; then
  echo
  printf '%-14s %10s %10s %10s %10s %-10s %8s\n' verse frames-in frames-out sec-in sec-out frames/dur work-s
  for r in "${rows[@]}"; do IFS='|' read -r a b c d e f g <<<"$r"; printf '%-14s %10s %10s %10s %10s %-10s %8s\n' "$a" "$b" "$c" "$d" "$e" "$f" "$g"; done
  echo
  echo "Watch: $out/<name>.side-by-side.mp4 (input | Python original | port). Look for: flicker between frames, seams at the edge of the mouth region,"
  echo "the lips' colour, and the held note of verse 2."
fi
