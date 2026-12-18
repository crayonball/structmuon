#!/bin/bash
# Create the Python environment (default ~/structmuon-venv; set STRUCTMUON_VENV to change it).
set -euo pipefail
VENV=${STRUCTMUON_VENV:-$HOME/structmuon-venv}
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[test]"
