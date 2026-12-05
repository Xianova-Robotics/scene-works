#!/usr/bin/env bash
# Refine the registered EP21 SfM keyframes with MAtCha, then fuse static background surfaces.
set -eo pipefail
code=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$code/../.." && pwd)
stage=$(realpath -m -- "$1")
asset=$(realpath -e -- "$2")
hands=$(realpath -e -- "$3")
mkdir -p -- "$stage"
source "$root/.runtime/matcha-env.sh"
cd "$matcha_source"
sfm="$stage/keyframes"
python "$code/ep21_keyframes.py" "$root/.runtime/ep21/sfm" "$sfm"
python scripts/align_charts.py -s "$sfm" -m "$sfm" -o "$stage" --config default
python "$code/ep21_background.py" "$sfm" "$stage" "$asset" "$hands"
