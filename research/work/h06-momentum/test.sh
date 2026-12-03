#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$0")
exec bash "$here/cpu.sh" -m pytest -q -p no:cacheprovider tests/h06_momentum
