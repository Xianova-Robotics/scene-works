#!/usr/bin/env bash
# Local FlowHMR entry point. All video paths and CLI options pass through unchanged.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo="$project_dir/.runtime/FlowHMR"
python="$project_dir/.runtime/flowhmr-env/bin/python"
export TORCH_HOME="${TORCH_HOME:-$repo/.cache/torch}"
if [[ -z ${FFMPEG:-} ]]; then
    export FFMPEG
    FFMPEG="$("$python" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
fi
# RGB interaction uses locally installed model assets; each path can be overridden.
runtime="$project_dir/.runtime"
mesh_project="${FLOWHMR_MESH_PROJECT:-$(dirname "$project_dir")/mesh_reconstruction/mesh-creat}"
export FLOWHMR_RGB_DEFAULT=1
export FLOWHMR_RGB_OUTPUT="${FLOWHMR_RGB_OUTPUT:-$project_dir/outputs/rgb-interaction}"
export FLOWHMR_MOGE_WEIGHTS="${FLOWHMR_MOGE_WEIGHTS:-$runtime/cache-ring/moge-2.pt}"
export FLOWHMR_MASK_WEIGHTS="${FLOWHMR_MASK_WEIGHTS:-$runtime/room-objects/detector.pth}"
export FLOWHMR_HAND_PYTHON="${FLOWHMR_HAND_PYTHON:-$runtime/handstudy/mp-env/bin/python}"
export FLOWHMR_HAND_MODEL="${FLOWHMR_HAND_MODEL:-$runtime/handstudy/hand_landmarker.task}"
export FLOWHMR_SAM2_WEIGHTS="${FLOWHMR_SAM2_WEIGHTS:-$mesh_project/checkpoints/sam2.1_hiera_large.pt}"
export PYTHONPATH="$runtime/MoGe2:$runtime/utils3d_moge:$mesh_project/third_party/sam2${PYTHONPATH:+:$PYTHONPATH}"
exec "$python" "$repo/run_v2m_demo_generation.py" "$@"
