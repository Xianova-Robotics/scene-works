matcha_workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
matcha_base="$(dirname -- "$matcha_workspace")/mesh_reconstruction/mesh-creat"
matcha_dependencies="$matcha_base/outputs/realsense-20261123/runtime"
matcha_source="$matcha_workspace/.runtime/MAtCha"
export CUDA_HOME="$matcha_dependencies/cuda121"
export PATH="$matcha_workspace/.runtime/venv/bin:$CUDA_HOME/bin:$matcha_base/.venv-sam3d/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$matcha_dependencies/render-gl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$matcha_source:$matcha_source/mast3r:$matcha_source/mast3r/asmk:$matcha_source/mast3r/dust3r:$matcha_source/2d-gaussian-splatting/submodules/tetra-triangulation"
export CUDA_VISIBLE_DEVICES="${MATCHA_GPU:-0}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
