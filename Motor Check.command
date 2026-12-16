#!/bin/bash
# Double-click: check which way each arm and leg motor turns and fix the
# backwards ones (see motor_check.py). Close the pose screen and Arduino's
# Serial Monitor first.
cd "$(dirname "$0")" || exit 1
./.venv/bin/python motor_check.py "$@"
echo
read -n 1 -s -r -p "Press any key to close."
