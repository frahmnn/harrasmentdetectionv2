#!/usr/bin/env bash
set -euo pipefail

python -m pip install -r requirements.txt

# Ultralytics depends on desktop OpenCV. Replace it with headless OpenCV for servers.
python -m pip uninstall -y opencv-python || true
python -m pip install --force-reinstall --no-deps "opencv-python-headless>=4.10"

python -c "import cv2; print('OpenCV headless ready:', cv2.__version__)"
