#!/usr/bin/env bash
# One-time setup for Motion 100. Safe to run again: prints READY when everything works.
set -e
cd "$(dirname "$0")/.."

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "NEED_FFMPEG: install ffmpeg (Mac: brew install ffmpeg · Windows: winget install ffmpeg · Linux: sudo apt install ffmpeg)"
  exit 1
fi

PYBIN=.venv/bin/python
[ -x .venv/Scripts/python.exe ] && PYBIN=.venv/Scripts/python.exe
if [ -x "$PYBIN" ] && "$PYBIN" -c "import cv2, PIL, numpy" 2>/dev/null; then
  "$PYBIN" scripts/fx.py --list >/dev/null && echo READY && exit 0
fi

PY=""
for v in python3.12 python3.13 python3.11 python3.10 python3 python; do
  if command -v "$v" >/dev/null 2>&1 && "$v" -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)' 2>/dev/null; then
    PY="$v"; break
  fi
done
if [ -z "$PY" ]; then
  echo "NEED_PYTHON: install Python 3.10 or newer from python.org, then run this again"
  exit 1
fi

"$PY" -m venv .venv
PYBIN=.venv/bin/python
[ -x .venv/Scripts/python.exe ] && PYBIN=.venv/Scripts/python.exe
"$PYBIN" -m pip install -q --upgrade pip
"$PYBIN" -m pip install -q -r requirements.txt
"$PYBIN" scripts/fx.py --list >/dev/null
echo READY
