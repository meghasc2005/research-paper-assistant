#!/bin/bash
# Research Paper Assistant — One-command setup script
# Usage: bash setup.sh
set -e

echo "╔══════════════════════════════════════════╗"
echo "║   Research Paper Assistant — Setup       ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# ──────────────────────────────────────────────
# Step 1: Check Python >= 3.11
# ──────────────────────────────────────────────
echo "  Checking Python version..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)

if [ "$PYTHON_MAJOR" -lt 3 ] || { [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 11 ]; }; then
    echo "✗ Python 3.11+ is required. Found: Python $PYTHON_VERSION"
    echo "  Install from: https://www.python.org/downloads/"
    exit 1
fi
echo "✓ Python $PYTHON_VERSION found"

# ──────────────────────────────────────────────
# Step 2: Create virtual environment
# ──────────────────────────────────────────────
echo ""
echo "  Creating virtual environment..."
python3 -m venv venv
echo "✓ Virtual environment created"

# ──────────────────────────────────────────────
# Step 3: Activate virtual environment
# ──────────────────────────────────────────────
# shellcheck disable=SC1091
source venv/bin/activate
echo "✓ Virtual environment activated"

# ──────────────────────────────────────────────
# Step 4: Upgrade pip
# ──────────────────────────────────────────────
echo ""
echo "  Upgrading pip..."
pip install --upgrade pip -q
echo "✓ pip upgraded"

# ──────────────────────────────────────────────
# Step 5: Install dependencies
# ──────────────────────────────────────────────
echo ""
echo "  Installing dependencies (this may take a few minutes)..."
pip install -r requirements.txt
echo "✓ Dependencies installed"

# ──────────────────────────────────────────────
# Step 6: Check Ollama is installed
# ──────────────────────────────────────────────
echo ""
echo "  Checking Ollama installation..."
if ! command -v ollama &> /dev/null; then
    echo "✗ Ollama not found. Install from: https://ollama.com/download"
    echo "  Then re-run this script."
    exit 1
fi
echo "✓ Ollama found"

# ──────────────────────────────────────────────
# Step 7: Ensure Ollama server is running
# ──────────────────────────────────────────────
echo ""
echo "  Checking Ollama server..."
if ! curl -s http://localhost:11434 > /dev/null 2>&1; then
    echo "  Starting Ollama server..."
    ollama serve &
    OLLAMA_PID=$!
    sleep 3
    echo "✓ Ollama started (PID: $OLLAMA_PID)"
else
    echo "✓ Ollama already running"
fi

# ──────────────────────────────────────────────
# Step 8: Pull required models
# ──────────────────────────────────────────────
echo ""
echo "  Pulling llama3.2 (~2GB — this may take a while)..."
ollama pull llama3.2
echo "✓ llama3.2 ready"

echo ""
echo "  Pulling nomic-embed-text (~274MB)..."
ollama pull nomic-embed-text
echo "✓ nomic-embed-text ready"

# ──────────────────────────────────────────────
# Step 9: Create .env from .env.example if missing
# ──────────────────────────────────────────────
echo ""
if [ ! -f .env ]; then
    cp .env.example .env
    echo "✓ Created .env from .env.example"
else
    echo "✓ .env already exists — skipping"
fi

# ──────────────────────────────────────────────
# Step 10: Create required data directories
# ──────────────────────────────────────────────
echo ""
echo "  Creating data directories..."
mkdir -p data/uploads data/chroma_db logs
echo "✓ Data directories created"

# ──────────────────────────────────────────────
# Step 11: Success banner
# ──────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════╗"
echo "║   ✅ Setup Complete!                      ║"
echo "║                                          ║"
echo "║   To launch the app:                     ║"
echo "║   source venv/bin/activate               ║"
echo "║   streamlit run app.py                   ║"
echo "║                                          ║"
echo "║   Then open: http://localhost:8501       ║"
echo "╚══════════════════════════════════════════╝"
