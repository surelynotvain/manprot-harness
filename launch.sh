#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
python="$here/runtime/bin/python3"
if [[ ! -x "$python" ]]; then python="$here/.venv/bin/python"; fi
if [[ ! -x "$python" ]]; then
    echo 'Run uv sync first or download the portable Linux release.' >&2
    exit 1
fi
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUTF8=1
if (( $# == 0 )); then set -- desktop; fi
if [[ $1 == drive ]]; then
    shift
    exec "$python" -B -u "$here/drive.py" "$@"
fi
exec "$python" -B -u "$here/harness.py" "$@"
