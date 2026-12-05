#!/usr/bin/env bash
# Use the room-aligned anatomy checkpoint and the temporal MANO track to build both videos.
set -eo pipefail
rebuild=false
if [[ ${1:-} == --rebuild-body ]]; then rebuild=true; shift; fi
if (( $# < 1 || $# > 2 )); then
    echo 'Usage: run_ep21_smplx.sh [--rebuild-body] NEW_OUTPUT_DIR [HAMER_POSE.npz]' >&2
    exit 2
fi
out=$(realpath -m -- "$1")
body_hand_options=()
if [[ $# == 2 ]]; then
    hands=$(realpath -- "$2")
    body_hand_options=(--hands "$hands")
fi
cd "$(dirname "$0")/.."
hands=${hands:-outputs/ep21-hand-pose/temporal/hamer_temporal_pose.npz}
source .runtime/egoenv.sh
preview_python="$m/.venv-mujoco-preview/bin/python"
# Publish a complete directory only after both videos have been produced.
mkdir -p -- "$(dirname "$out")"
if [[ -e "$out" || -L "$out" ]]; then echo "Output already exists: $out" >&2; exit 1; fi
stage=$(mktemp -d -- "$(dirname "$out")/.ep21-smplx.XXXXXXXX")
trap 'echo "Incomplete run in $stage" >&2' ERR
body=outputs/ep21-tray-transfer/human-anatomy
if "$rebuild"; then
    work=$(mktemp -d)
    trap 'echo "Intermediate body fits: $work; incomplete output: $stage" >&2' ERR
    python .runtime/ep21/human/pnp.py --output-dir "$work/camera"
    python .runtime/ep21/human/fit_body.py --body-root "$work" --camera "$work/camera/trackedcam.npz" "${body_hand_options[@]}"
    python scripts/refine_ep21_gait.py --body-root "$work" --fit-height
    python scripts/refine_ep21_upper.py --body-root "$work"
    python scripts/fit_ep21_joint_walk.py --body-root "$work"
    python scripts/fit_ep21_anatomy.py --body-root "$work"
    body="$work/human-anatomy"
fi
python scripts/fit_ep21_hamer.py --body-dir "$body" --refine-wrists --hands "$hands" --output-dir "$stage"
python scripts/check_ep21_smplx.py "$stage" "$hands"
python .runtime/ep21/human/package_scene.py --output-dir "$stage"
export MUJOCO_GL=egl LP_NUM_THREADS=6
for view in body hands; do
    options=()
    if [[ $view == hands ]]; then options+=(--hands); fi
    "$preview_python" .runtime/ep21/human/render.py --output-dir "$stage" "${options[@]}"
done
mv -T -- "$stage" "$out"
if "$rebuild"; then rm -r -- "$work"; fi
