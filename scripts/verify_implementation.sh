#!/bin/bash
# Verification script for ASR engine implementation

set -e

echo "=================================="
echo "ASR Engine Implementation Verification"
echo "=================================="

# Check if we're in the right directory
if [ ! -f "pyproject.toml" ]; then
    echo "Error: Must be run from project root"
    exit 1
fi

echo ""
echo "1. Checking code style with ruff..."
echo "----------------------------------"
python -m ruff check src/rtt/engines/types.py || true
python -m ruff check src/rtt/engines/model_loader.py || true
python -m ruff check src/rtt/engines/asr_worker.py || true

echo ""
echo "2. Checking type annotations with mypy..."
echo "----------------------------------"
python -m mypy src/rtt/engines/types.py || true
python -m mypy src/rtt/engines/model_loader.py || true
python -m mypy src/rtt/engines/asr_worker.py || true

echo ""
echo "3. Running unit tests..."
echo "----------------------------------"
python -m pytest tests/unit/test_model_loader.py -v
python -m pytest tests/unit/test_asr_worker.py -v

echo ""
echo "4. Checking test coverage..."
echo "----------------------------------"
python -m pytest tests/unit/test_model_loader.py tests/unit/test_asr_worker.py \
    --cov=src/rtt/engines --cov-report=term-missing

echo ""
echo "5. Verifying imports..."
echo "----------------------------------"
python -c "from rtt.engines import ParakeetModelLoader; print('✓ ParakeetModelLoader')"
python -c "from rtt.engines import ASRWorker; print('✓ ASRWorker')"
python -c "from rtt.engines import InferenceRequest, InferenceResponse; print('✓ Types')"
python -c "from rtt.engines.asr import ASREngine; print('✓ ASREngine')"

echo ""
echo "=================================="
echo "Verification Complete!"
echo "=================================="
