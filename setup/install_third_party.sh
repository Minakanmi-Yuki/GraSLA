#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
deps=${1:-"$root/deps"}
mkdir -p "$deps"
install_pinned() {
    local name=$1 url=$2 revision=$3 patch
    shift 3
    if [[ ! -d "$deps/$name" ]]; then
        git clone "$url" "$deps/$name"
        git -C "$deps/$name" checkout --detach "$revision"
    fi
    [[ $(git -C "$deps/$name" rev-parse HEAD) == "$revision" ]]
    for patch in "$@"; do
        if ! git -C "$deps/$name" apply --reverse --check "$root/setup/patches/$patch" 2>/dev/null; then
            git -C "$deps/$name" apply "$root/setup/patches/$patch"
        fi
    done
    python -m pip install --no-build-isolation "$deps/$name"
}
install_pinned MinkowskiEngine https://github.com/NVIDIA/MinkowskiEngine.git 02fc608bea4c0549b0a7b00ca1bf15dee4a0b228 grasp-me-cuda128-headers.patch
install_pinned graspnetAPI https://github.com/graspnet/graspnetAPI.git eb57dd2092d8dbe05312a29c3d0c22f3226efbfc grasp-api-numpy126.patch
python -m pip install --no-build-isolation "$root/third_party/GSNet/pointnet2"
python -m pip install --no-build-isolation "$root/third_party/GSNet/knn"
