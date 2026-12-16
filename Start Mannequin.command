#!/bin/bash
# Double-click this in Finder to start the pose screen.
# First run sets everything up (a few minutes); after that it starts right away.
cd "$(dirname "$0")/app" || exit 1
echo "Mannequin pose screen"
echo

if [ ! -x .venv/bin/python ]; then
  PY=""
  for c in python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
  if [ -z "$PY" ]; then
    echo "Python 3 isn't installed. Get it from https://www.python.org/downloads/ and try again."
    read -n 1 -s -r -p "Press any key to close."; exit 1
  fi
  echo "First-time setup with $PY ..."
  "$PY" -m venv .venv || { read -n 1 -s -r -p "Setup failed. Press any key to close."; exit 1; }
fi

if [ ! -f .venv/.installed ] || [ requirements.txt -nt .venv/.installed ]; then
  echo "Installing / updating packages ..."
  ./.venv/bin/pip install -q --upgrade pip
  if ./.venv/bin/pip install -q -r requirements.txt; then
    touch .venv/.installed
  else
    read -n 1 -s -r -p "Install failed (see above). Press any key to close."; exit 1
  fi
fi

echo "Starting. Close Arduino's Serial Monitor if it's open."
echo "If macOS asks for camera access, allow it, then double-click this again."
echo
./.venv/bin/python kiosk.py "$@"
echo
read -n 1 -s -r -p "Closed. Press any key to close this window."
