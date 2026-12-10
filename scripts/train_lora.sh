#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m stage2.train --rank "${1:-4}"
