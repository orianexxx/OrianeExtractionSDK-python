#!/bin/bash

# Script to install Flash Attention and xFormers optimizations
# Author: Alex Colls

set -e

echo "Installing optimizations for Jina CLIP model..."

# Check if CUDA is available
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'"

# Get CUDA version for compatibility
CUDA_VERSION=$(python3 -c "import torch; print(torch.version.cuda)")
echo "Detected CUDA version: $CUDA_VERSION"

# Set CUDA_HOME if not already set
if [[ -z "$CUDA_HOME" ]]; then
    # Try to find CUDA installation
    if [[ -d "/usr/local/cuda" ]]; then
        export CUDA_HOME="/usr/local/cuda"
    elif [[ -d "/usr/local/cuda-12.4" ]]; then
        export CUDA_HOME="/usr/local/cuda-12.4"
    elif [[ -d "/usr/local/cuda-12.6" ]]; then
        export CUDA_HOME="/usr/local/cuda-12.6"
    else
        echo "Warning: Could not automatically detect CUDA_HOME"
    fi
fi

if [[ -n "$CUDA_HOME" ]]; then
    echo "Using CUDA_HOME: $CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
fi

# Check if we're in a virtual environment or need --break-system-packages
if [[ "$VIRTUAL_ENV" != "" ]] || [[ "$CONDA_DEFAULT_ENV" != "" ]]; then
    echo "Using virtual environment: $VIRTUAL_ENV$CONDA_DEFAULT_ENV"
    PIP_INSTALL_CMD="pip install"
else
    echo "Using --break-system-packages flag for system installation"
    PIP_INSTALL_CMD="pip install --break-system-packages"
fi

# Install Flash Attention
echo "Installing Flash Attention..."
$PIP_INSTALL_CMD flash-attn --no-build-isolation

# Install xFormers
echo "Installing xFormers..."
if [[ "$CUDA_VERSION" == "12.6" ]]; then
    # For CUDA 12.6, install from PyPI
    $PIP_INSTALL_CMD xformers
else
    # For other CUDA versions, let pip handle it
    $PIP_INSTALL_CMD xformers
fi

# Install additional transformers optimizations
echo "Installing additional optimizations..."
$PIP_INSTALL_CMD accelerate

echo "✅ All optimizations installed successfully!"
echo ""
echo "The following warnings should now be resolved:"
echo "- Flash attention warning"
echo "- xFormers warning" 
echo "- Slow image processor warning (will be fixed in model loading code)"
