#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
exec python -m grasla.train --config "$root/configs/train_libero_4gpu.yaml" "$@"
