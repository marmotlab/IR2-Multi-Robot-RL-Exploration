#!/usr/bin/env bash
# One hybrid test map with the released policy: PASS when all 4 robots know >= 99 % of the map.
set -euo pipefail
out="${IR2_OUT:-$(mktemp -d)}"
cd "$(dirname "$0")/.."
python docker/run_episode.py --set hybrid --episode "${IR2_EPISODE:-390}" --out "$out/demo.npz"
python docker/judge_demo.py "$out/demo.npz"
