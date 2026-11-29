#!/bin/sh
# Prefer the existing study environment; a portable Python environment also works.
set -eu
code_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -n "${ASSIGNMENT7_PYTHON:-}" ]; then
  task_python="$ASSIGNMENT7_PYTHON"
elif [ -x "$code_dir/../../../.venv/bin/python" ]; then
  task_python="$code_dir/../../../.venv/bin/python"
else
  task_python=python3
fi
# The original macOS LightGBM environment needs this installed OpenMP library.
if [ -d "$code_dir/../../../.venv/lib/python3.12/site-packages/sklearn/.dylibs" ]; then
  export DYLD_LIBRARY_PATH="$code_dir/../../../.venv/lib/python3.12/site-packages/sklearn/.dylibs${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$code_dir/outputs/.matplotlib"
export XDG_CACHE_HOME="$code_dir/outputs/.cache"
mode=${1:-results}
if [ "$#" -gt 0 ]; then shift; fi
case "$mode" in
  results) exec "$task_python" "$code_dir/execute_notebook.py" "$@" ;;
  verify) exec "$task_python" "$code_dir/src/verify_local.py" "$@" ;;
  infer) exec "$task_python" -c "import sys; sys.path.insert(0,sys.argv[1]); from predict import predict_synthetic; print(predict_synthetic().to_string(index=False))" "$code_dir/src" ;;
  train) exec "$task_python" "$code_dir/src/training.py" "$@" ;;
  *) echo 'Usage: ./run.sh [results|verify|infer|train --output NEW_PRIVATE_FOLDER ...]'; exit 2 ;;
esac
