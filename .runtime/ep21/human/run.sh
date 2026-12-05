#!/usr/bin/env bash
# Without arguments, keep the original EP21 developer workflow.
set -eo pipefail
code=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$code/../../.." && pwd)
repo="$root/.runtime/EgoMo3R"
source "$root/.runtime/egoenv.sh"
data_root="$repo/assets"
result_root="$repo/outputs"
logs="$code"
prepare=()
if (( $# )); then
    [[ $# == 2 ]] || { echo 'Expected VIDEO NEW_STAGE_DIR' >&2; exit 2; }
    video=$(realpath -e -- "$1")
    stage=$(realpath -m -- "$2")
    mkdir -- "$stage"
    data_root="$stage/data"
    result_root="$stage/outputs"
    logs="$stage"
    prepare=(--video "$video")
fi
python "$code/prepare.py" --output-dir "$data_root/ring" "${prepare[@]}"
cd "$repo"
run() {
    export CUDA_VISIBLE_DEVICES="$1" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
    for s in 1 2 3 4; do
        python "$code/optimize.py" config "./config/stage${s}.yaml" \
            data_root "$data_root" output_root "$result_root" inputs.dataset_name ring \
            inputs.sample_name "ep21_$2" optim.dtype float32 optim.num_iters 200 || return 1
    done
}
read -ra devices <<< "${EGO_WINDOW_GPUS:-2 3 4}"
if (( ${#devices[@]} != 3 )); then echo 'EGO_WINDOW_GPUS needs three window GPU indices' >&2; exit 2; fi
windows=(000 067 133)
pids=()
for i in 0 1 2; do
    run "${devices[i]}" "${windows[i]}" > "$logs/w${windows[i]}.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
exit "$status"
