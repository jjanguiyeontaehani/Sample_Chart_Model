#!/usr/bin/env sh
# 저장소 루트에서 CPU 전용 테스트 실행. 사용: sh scripts/test.sh [pytest 인자...]
set -e
cd "$(dirname "$0")/.."
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=python; fi
CUDA_VISIBLE_DEVICES="" exec "$PY" -m pytest "$@"
