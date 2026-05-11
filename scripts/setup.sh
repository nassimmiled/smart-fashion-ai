#!/bin/bash
set -e

echo "=== Smart Fashion AI - Setup Script ==="
echo ""

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Clone OOTDiffusion if not already present
if [ ! -d "OOTDiffusion" ]; then
    echo "[1/4] Cloning OOTDiffusion repository..."
    git clone https://github.com/levihsu/OOTDiffusion.git
else
    echo "[1/4] OOTDiffusion already cloned, skipping..."
fi

# Create conda environment (if conda is available)
if command -v conda &> /dev/null; then
    echo "[2/4] Setting up conda environment..."
    conda create -n smart-fashion-ai python=3.10 -y 2>/dev/null || true
    echo "Activate with: conda activate smart-fashion-ai"
else
    echo "[2/4] Conda not found, using current Python environment..."
fi

# Install dependencies
echo "[3/4] Installing Python dependencies..."
pip install -r requirements.txt

# Download model checkpoints
echo "[4/4] Downloading model checkpoints from Hugging Face..."
python scripts/download_models.py

echo ""
echo "=== Setup complete! ==="
echo "Run the app with: python app/main.py"
