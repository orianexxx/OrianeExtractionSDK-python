#!/bin/bash

# OrianeExtractionSDK Setup Script
# This script sets up the development environment for the SDK

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}🚀 Setting up OrianeExtractionSDK...${NC}"

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo -e "${YELLOW}📁 Project directory: $PROJECT_DIR${NC}"

# Create virtual environment if it doesn't exist
if [ ! -d "$PROJECT_DIR/venv" ]; then
    echo -e "${YELLOW}🐍 Creating Python virtual environment...${NC}"
    python3 -m venv "$PROJECT_DIR/venv"
fi

# Activate virtual environment
echo -e "${YELLOW}🔄 Activating virtual environment...${NC}"
source "$PROJECT_DIR/venv/bin/activate"

# Upgrade pip
echo -e "${YELLOW}⬆️ Upgrading pip...${NC}"
pip install --upgrade pip

# Install requirements
if [ -f "$PROJECT_DIR/requirements.txt" ]; then
    echo -e "${YELLOW}📦 Installing requirements...${NC}"
    pip install -r "$PROJECT_DIR/requirements.txt"
else
    echo -e "${YELLOW}📦 Installing basic dependencies...${NC}"
    pip install python-dotenv opencv-python numpy torch transformers pillow boto3 psycopg2-binary qdrant-client
fi

# Install SDK in development mode
echo -e "${YELLOW}🔧 Installing SDK in development mode...${NC}"
pip install -e "$PROJECT_DIR"

# Create .env file if it doesn't exist
if [ ! -f "$PROJECT_DIR/.env" ]; then
    echo -e "${YELLOW}⚙️ Creating .env file from template...${NC}"
    cp "$PROJECT_DIR/.env.example" "$PROJECT_DIR/.env"
    echo -e "${GREEN}✅ Created .env file. Please configure it with your settings.${NC}"
else
    echo -e "${GREEN}✅ .env file already exists.${NC}"
fi

# Create necessary directories
echo -e "${YELLOW}📁 Creating necessary directories...${NC}"
mkdir -p /tmp/oriane
mkdir -p /tmp/oriane/frames
mkdir -p "$PROJECT_DIR/logs"

# Check system dependencies
echo -e "${YELLOW}🔍 Checking system dependencies...${NC}"

# Check for ffmpeg
if command -v ffmpeg &> /dev/null; then
    echo -e "${GREEN}✅ ffmpeg is installed${NC}"
else
    echo -e "${RED}❌ ffmpeg is not installed. Please install it:${NC}"
    echo -e "${YELLOW}   Ubuntu/Debian: sudo apt-get install ffmpeg${NC}"
    echo -e "${YELLOW}   macOS: brew install ffmpeg${NC}"
    echo -e "${YELLOW}   CentOS/RHEL: sudo yum install ffmpeg${NC}"
fi

# Check for CUDA (optional)
if command -v nvidia-smi &> /dev/null; then
    echo -e "${GREEN}✅ NVIDIA GPU detected${NC}"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
else
    echo -e "${YELLOW}⚠️ NVIDIA GPU not detected. CPU inference will be used.${NC}"
fi

# Check Python version
PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
echo -e "${GREEN}✅ Python version: $PYTHON_VERSION${NC}"

echo -e "${GREEN}🎉 Setup completed successfully!${NC}"
echo -e "${YELLOW}📝 Next steps:${NC}"
echo -e "   1. Configure your .env file with your settings"
echo -e "   2. Run tests: ./scripts/test.sh"
echo -e "   3. Try the example: python3 examples/basic_usage.py"
echo -e ""
echo -e "${GREEN}🔧 To activate the environment in the future:${NC}"
echo -e "   source venv/bin/activate"
