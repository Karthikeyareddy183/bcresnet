#!/usr/bin/env bash
# =====================================================================
# setup_sherpa_engine.sh
# Creates an isolated virtual environment and downloads the 904-speaker
# Sherpa-ONNX Piper VITS model for Wake Word TTS Dataset Generation.
# =====================================================================

set -e

# Define root paths
ENGINE_DIR="engines/sherpa_onnx"
VENV_DIR="$ENGINE_DIR/venv"
MODEL_DIR="$ENGINE_DIR/models/vits-piper-en_US-libritts_r-medium"
OUTPUT_DIR="output_dataset"

echo "[1/5] Creating directory structure..."
mkdir -p "$ENGINE_DIR/models"
mkdir -p "$OUTPUT_DIR/ok"
mkdir -p "$OUTPUT_DIR/tara"
mkdir -p "$OUTPUT_DIR/stop"

echo "[2/5] Creating isolated Python virtual environment..."
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

echo "[3/5] Installing Sherpa-ONNX and audio processing packages..."
pip install --upgrade pip
pip install sherpa-onnx soundfile numpy pandas

echo "[4/5] Downloading 904-speaker Piper VITS model..."
cd "$ENGINE_DIR/models"
if [ ! -d "vits-piper-en_US-libritts_r-medium" ]; then
    curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-libritts_r-medium.tar.bz2
    tar xvf vits-piper-en_US-libritts_r-medium.tar.bz2
    rm vits-piper-en_US-libritts_r-medium.tar.bz2
    echo "Model extracted successfully."
else
    echo "Model directory already exists. Skipping download."
fi

cd - > /dev/null

echo "[5/5] Setup complete! Virtual environment ready at: $VENV_DIR"
