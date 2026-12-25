#!/bin/sh
# Local senses server (YOLO + PaddleOCR). Examples:
#   bin/serve.sh                  # http://127.0.0.1:8765 (this machine)
#   bin/serve.sh --lan --https    # phone on same Wi-Fi, token printed
cd "$(dirname "$0")/.." || exit 1
exec .venv/bin/python server/app.py "$@"
