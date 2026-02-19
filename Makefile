# AutoScanAI Makefile
# ====================
#
# Usage:
#   make demo          - Generate all demo artifacts to demo_artifacts/latest/
#   make demo-ts       - Generate artifacts with timestamp folder
#   make demo-clean    - Remove all demo artifacts
#   make test          - Run unit tests
#   make lint          - Run linting
#

PYTHON := python3
DEMO_DIR := demo_artifacts/latest
SCRIPTS_DIR := scripts

.PHONY: demo demo-ts demo-clean test test-smoke test-manifest lint help

# Default target
help:
	@echo "AutoScanAI Makefile Targets"
	@echo "==========================="
	@echo ""
	@echo "  make demo          Generate all demo artifacts to demo_artifacts/latest/"
	@echo "  make demo-ts       Generate artifacts with timestamp folder"
	@echo "  make demo-clean    Remove all demo artifacts"
	@echo "  make test          Run unit tests"
	@echo "  make lint          Run linting"
	@echo ""

# Generate all demo artifacts to demo_artifacts/latest/
demo:
	@echo "=============================================="
	@echo "Generating Demo Artifacts"
	@echo "=============================================="
	@rm -rf $(DEMO_DIR)
	@mkdir -p $(DEMO_DIR)
	$(PYTHON) $(SCRIPTS_DIR)/make_demo_artifacts.py --outdir $(DEMO_DIR) --skip-ui
	@echo ""
	@echo "=============================================="
	@echo "Generated Files:"
	@echo "=============================================="
	@find $(DEMO_DIR) -type f | sort
	@echo ""
	@echo "Total: $$(find $(DEMO_DIR) -type f | wc -l) files"
	@echo "Location: $(DEMO_DIR)/"

# Generate with timestamp folder
demo-ts:
	@echo "Generating demo artifacts with timestamp..."
	$(PYTHON) $(SCRIPTS_DIR)/make_demo_artifacts.py --skip-ui

# Clean demo artifacts
demo-clean:
	@echo "Removing demo artifacts..."
	rm -rf demo_artifacts/
	@echo "Done."

# Run tests
test:
	@echo "Running tests..."
	$(PYTHON) -m pytest tests/ -v --tb=short

# Run smoke tests (fast validation)
test-smoke:
	@echo "Running smoke tests..."
	$(PYTHON) $(SCRIPTS_DIR)/smoke_test_core.py

# Run manifest tests
test-manifest:
	@echo "Running manifest tests..."
	$(PYTHON) -m pytest tests/test_model_manifest.py -v --tb=short

# Run spatial metadata tests
test-spatial:
	$(PYTHON) $(SCRIPTS_DIR)/test_spatial_metadata.py

# Run 3D status demo
test-3d:
	$(PYTHON) $(SCRIPTS_DIR)/demo_3d_status.py --synthetic

# Run tumor burden tests
test-burden:
	$(PYTHON) $(SCRIPTS_DIR)/test_relative_tumor_burden.py

# Lint
lint:
	@echo "Running linting..."
	$(PYTHON) -m flake8 src/ --max-line-length=120 --ignore=E501,W503
