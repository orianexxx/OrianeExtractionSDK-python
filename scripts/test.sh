#!/bin/bash

# OrianeExtractionSDK Test Script
# This script runs all tests for the SDK

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}🧪 Running OrianeExtractionSDK Tests...${NC}"

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Activate virtual environment if it exists
if [ -d "$PROJECT_DIR/venv" ]; then
    echo -e "${YELLOW}🔄 Activating virtual environment...${NC}"
    source "$PROJECT_DIR/venv/bin/activate"
fi

# Change to project directory
cd "$PROJECT_DIR"

# Run different types of tests
echo -e "${YELLOW}📦 Testing imports...${NC}"
python3 -c "
try:
    from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig
    print('✅ Core imports successful')
except Exception as e:
    print(f'❌ Import error: {e}')
    exit(1)
"

echo -e "${YELLOW}⚙️ Testing configuration...${NC}"
python3 -c "
try:
    from oriane_extraction_sdk.config import SDKConfig
    config = SDKConfig()
    print('✅ Configuration test successful')
except Exception as e:
    print(f'❌ Configuration error: {e}')
    exit(1)
"

echo -e "${YELLOW}🔧 Testing SDK initialization...${NC}"
python3 -c "
try:
    from oriane_extraction_sdk import OrianeExtractionSDK, SDKConfig
    # Test with local mode and test mode to avoid external dependencies
    config = SDKConfig(
        local_mode=True,
        skip_upload=True,
        test_mode=True
    )
    
    sdk = OrianeExtractionSDK(config=config)
    print('✅ SDK initialization successful')
except Exception as e:
    print(f'❌ SDK initialization error: {e}')
    exit(1)
"

# Run unit tests if they exist
if [ -d "$PROJECT_DIR/tests" ]; then
    echo -e "${YELLOW}🧪 Running unit tests...${NC}"
    python3 -m pytest tests/ -v || echo -e "${RED}❌ Some tests failed${NC}"
else
    echo -e "${YELLOW}⚠️ No unit tests directory found${NC}"
fi

# Run integration tests if they exist
if [ -f "$PROJECT_DIR/tests/test_integration.py" ]; then
    echo -e "${YELLOW}🔗 Running integration tests...${NC}"
    python3 -m pytest tests/test_integration.py -v || echo -e "${RED}❌ Integration tests failed${NC}"
fi

# Check code quality if available
if command -v flake8 &> /dev/null; then
    echo -e "${YELLOW}🔍 Running code quality checks...${NC}"
    flake8 oriane_extraction_sdk/ --max-line-length=88 --ignore=E203,W503 || echo -e "${RED}❌ Code quality issues found${NC}"
fi

# Check type hints if available
if command -v mypy &> /dev/null; then
    echo -e "${YELLOW}📝 Running type checking...${NC}"
    mypy oriane_extraction_sdk/ --ignore-missing-imports || echo -e "${RED}❌ Type checking issues found${NC}"
fi

echo -e "${GREEN}🎉 Test suite completed!${NC}"
