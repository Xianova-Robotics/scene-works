#!/usr/bin/env bash
# Fetch the three source trees at their recorded revisions and apply the local changes.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
runtime="$here/../.runtime"

restore() {
    local name=$1 url=$2 revision=$3
    local target="$runtime/$name" patch="$here/$name.patch"
    if [[ ! -e "$target" ]]; then
        GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout "$url" "$target"
        GIT_LFS_SKIP_SMUDGE=1 git -C "$target" checkout --detach "$revision"
    fi
    if [[ ! -d "$target/.git" || $(git -C "$target" rev-parse HEAD) != "$revision" ]]; then
        echo "Expected $name at $revision in $target" >&2
        return 1
    fi
    if git -C "$target" apply --reverse --check "$patch" 2>/dev/null; then
        return
    fi
    git -C "$target" apply --check "$patch"
    git -C "$target" apply "$patch"
}

restore FlowHMR https://github.com/flowhmr/flowhmr.git 269e76caad020bd0c02ac6f4eec82ea7a5f3f985
restore EgoMo3R https://github.com/chaitanya100100/EgoMo3R.git b22394110c7e0096ae294205f2d6c57a95a9e28d
restore MAtCha https://github.com/anttwo/MAtCha.git b119fd96e484fc81eb40623c1ea92ad3dbd3c21e
