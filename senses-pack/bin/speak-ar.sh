#!/bin/sh
# Usage: echo 'مرحبا' | bin/speak-ar.sh output.wav
cd "$(dirname "$0")/.." || exit 1
exec .venv/bin/piper -m models/ar_JO-kareem-medium.onnx -f "${1:-output/piper-ar.wav}"
