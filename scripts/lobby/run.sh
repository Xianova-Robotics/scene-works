#!/usr/bin/env bash
# Usage: run.sh INPUT_VIDEO CHAIR_ASSET_ZIP NEW_OUTPUT_DIRECTORY
set -eo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: $0 INPUT_VIDEO CHAIR_ASSET_ZIP NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi

code=$(cd "$(dirname "$0")" && pwd)
video=$(realpath -e -- "$1")
chair=$(realpath -e -- "$2")
out=$(realpath -m -- "$3")
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out" || { echo "Choose a fresh output directory: $out" >&2; exit 1; }
cd "$out"
mkdir logs

run_stage() {
    local log=$1
    shift
    echo "$log"
    "$@" > "logs/$log.log" 2>&1 || { tail -25 "logs/$log.log" >&2; return 1; }
}

export MATCHA_MATCHING_STRIDE="${MATCHA_MATCHING_STRIDE:-3}"
source "$code/../../.runtime/matcha-env.sh"
sfm="$out/mast3r_sfm"
gaussians="$out/free_gaussians"
weights="$matcha_source/mast3r/checkpoints"

run_stage prepare python "$code/prepare.py" "$video"
# MASt3R creates and removes ./tmp. Each run has its own working directory.
run_stage sfm python "$matcha_source/mast3r/run_mast3r.py" \
    --scene_path "$out/frames" --output_dir "$sfm" \
    --weights_path "$weights/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth" \
    --retrieval_model "$weights/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth" \
    --min_conf_thr 0 --matching_conf_thr 0 --fix_principal_point --use_all_images \
    --image_size 512 --max_window_size 6 --max_refid 6

# The upstream alignment tool loads its YAML relative to the MAtCha source directory.
align() (
    cd "$matcha_source"
    python scripts/align_charts.py -s "$sfm" -m "$sfm" -o "$sfm" --config default
)
run_stage align align
run_stage refine python "$matcha_source/2d-gaussian-splatting/train_with_charts.py" \
    -s "$sfm" -m "$gaussians" --iterations 2200 --densify_until_iter 0 \
    --opacity_reset_interval 3000 --depth_ratio .5 --use_mip_filter \
    --normal_consistency_from 1600 --distortion_from 900
run_stage mesh python "$matcha_source/2d-gaussian-splatting/extract_mesh_adaptive_tsdf.py" \
    --source_path "$sfm" --model_path "$gaussians" --iteration 2200 \
    --downsample_ratio .12 --gaussian_flatness .0002 --depth_ratio 1 \
    --interpolate_depth --interpolation_mode bilinear --truncation_margin .005 \
    --filter_mesh --texture_mesh --output_dir "$out/tetra_meshes"

# SAM uses a different Python and CUDA extensions. Keep its environment local to this stage.
reconstruct_bin() (
    export CC="$CUDA_HOME/bin/x86_64-conda-linux-gnu-cc"
    export CXX="$CUDA_HOME/bin/x86_64-conda-linux-gnu-c++"
    export CUDAHOSTCXX="$CXX" TORCH_HOME="$matcha_dependencies/torch-hub"
    export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4 LIDRA_SKIP_INIT=1
    export ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa
    export PYTHONPATH="$matcha_base/scripts:$matcha_base/third_party/sam2"
    "$matcha_base/.venv-sam3d/bin/python" "$code/bin_asset.py" "$matcha_base"
)
run_stage bin reconstruct_bin
run_stage assemble python "$code/assemble.py" "$chair" "$video"
run_stage validate env -u PYTHONPATH -u LD_LIBRARY_PATH MUJOCO_GL=egl \
    "$matcha_base/.venv-mujoco-preview/bin/python" "$code/render.py" \
    "$out/lobby_mjcf.zip" "$out/test_walkthrough.mp4"
