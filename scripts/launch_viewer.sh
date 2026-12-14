#!/bin/sh
set -eu

usage="Usage: $0 RUN_DIR [--port PORT]"
case ${1-} in
  -h|--help) echo "$usage"; exit 0 ;;
  ''|-*) echo "$usage" >&2; exit 2 ;;
  /*) run=$1 ;;
  *) run=$PWD/$1 ;;
esac
shift

cd "$(dirname "$0")/.."
exec uv run --no-sync python -m tools.experiments.viewer --run-dir "$run" "$@"
