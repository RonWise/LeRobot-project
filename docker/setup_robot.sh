#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ROBOT_ENV=${SO101_ROBOT_ENV:-"$ROOT/.venv"}
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo 'Linux x86_64 required'; exit 2; }
[[ ! -e "$ROBOT_ENV" ]] || { echo 'Choose a new SO101_ROBOT_ENV; existing environment is not modified'; exit 2; }
command -v ffmpeg >/dev/null
python3.12 -m venv "$ROBOT_ENV"
"$ROBOT_ENV/bin/python" -m pip install 'pip==25.3'
"$ROBOT_ENV/bin/python" -m pip install 'torch==2.7.1' 'torchvision==0.22.1' --index-url https://download.pytorch.org/whl/cu128
"$ROBOT_ENV/bin/python" -m pip install --no-deps --find-links "$ROOT/docker/wheels" -r "$ROOT/docker/robot-lock.txt"
"$ROBOT_ENV/bin/python" -m pip install --no-deps "$ROOT"/docker/wheels/lerobot-*.whl
"$ROBOT_ENV/bin/python" -m pip check
cd "$ROOT"
"$ROBOT_ENV/bin/python" -m openreal2sim.learning.so101.lab_deployment.cli env
