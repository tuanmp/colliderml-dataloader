#!/usr/bin/env bash
# setup.sh — Bootstrap colliderml-dataloader development environment.
#
# Usage:
#   source setup.sh           # sets env vars + installs deps
#   bash setup.sh             # installs deps only (env vars won't propagate)
#
# This script:
#   1. Sets COLLIDERML_DATA_DIR (if not already set)
#   2. Installs the package + dev deps with uv
#   3. Optionally downloads the ColliderML dataset from HuggingFace

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# 1. Data directory
# ---------------------------------------------------------------------------

# Default: use the same cache location as the segment-to-track project.
# Override by setting COLLIDERML_DATA_DIR before sourcing this script.
if [ -z "${COLLIDERML_DATA_DIR:-}" ]; then
    COLLIDERML_DATA_DIR="${HOME}/.cache/colliderml"
    export COLLIDERML_DATA_DIR
fi

echo "COLLIDERML_DATA_DIR=${COLLIDERML_DATA_DIR}"

# ---------------------------------------------------------------------------
# 2. Environment file (for uv)
# ---------------------------------------------------------------------------

# Create .env so uv picks up the variable automatically.
cat > "${ROOT_DIR}/.env" <<EOF
COLLIDERML_DATA_DIR=${COLLIDERML_DATA_DIR}
EOF

echo "Wrote .env"

# ---------------------------------------------------------------------------
# 3. Install dependencies
# ---------------------------------------------------------------------------

echo "Installing dependencies..."
cd "${ROOT_DIR}"
uv sync --group dev

# ---------------------------------------------------------------------------
# 4. Verify
# ---------------------------------------------------------------------------

echo ""
echo "Running smoke test..."
uv run python -c "
from colliderml_dataloader import ColliderMLDataModule, ColliderMLDataset
print('Import OK — colliderml-dataloader is ready.')
"

echo ""
echo "============================================================"
echo " Setup complete."
echo ""
echo " To download the colliderML dataset (if not already cached):"
echo ""
echo "   uv run huggingface-cli download CERN/ColliderML-Release-1 \\"
echo "     --repo-type dataset \\"
echo "     --local-dir \"\${COLLIDERML_DATA_DIR}\" \\"
echo "     --include 'ttbar*/train-*.parquet'"
echo ""
echo " To run tests:            uv run pytest tests/ -v"
echo " To use in another project: see README.md"
echo "============================================================"
