# AutoScanAI - Claude Code Guide

## Install Dependencies

```bash
# Core dependencies
pip install -r requirements.txt

# Web app dependencies (Flask)
pip install -r requirements_webapp.txt

# Streamlit (optional)
pip install streamlit
```

## Run Dev Server

```bash
# Flask app (port 5001)
python app.py

# Flask app (full-featured, port 5001)
python app_flask.py

# Streamlit app (port 8501)
streamlit run app_streamlit.py
```

## Lint / Format / Typecheck

```bash
# Lint (flake8)
make lint
# Or directly:
python3 -m flake8 src/ --max-line-length=120 --ignore=E501,W503
```

No formatter or type checker is currently configured.

## Run Tests

```bash
# All unit tests
make test
# Or directly:
python3 -m pytest tests/ -v --tb=short

# Specific test suites
make test-spatial   # Spatial metadata tests
make test-3d        # 3D visualization tests
make test-burden    # Tumor burden tests
```

## Folder Structure

```
AutoScanAI/
├── src/              # Core Python modules (models, loaders, training, viz)
├── tests/            # Unit tests (pytest)
├── scripts/          # Utility and demo scripts
├── configs/          # Configuration files (YAML, JSON)
├── models/           # Trained model weights
├── data/             # Datasets
├── docs/             # Documentation
├── static/           # Static web assets (CSS, JS, images)
├── templates/        # Flask HTML templates
├── outputs/          # Pipeline outputs
├── results/          # Evaluation results
├── demo_artifacts/   # Generated demo assets
├── app.py            # Flask app entry point
├── app_flask.py      # Full-featured Flask app
├── app_streamlit.py  # Streamlit app
├── Makefile          # Build/test commands
└── requirements.txt  # Python dependencies
```

## Naming & Style Conventions

- **Max line length:** 120 characters
- **Linter:** flake8 (ignores E501, W503)
- **Test files:** `test_*.py` in `tests/` directory
- **Module imports:** Use relative imports within `src/`
- **Configuration:** YAML for model configs, JSON for label maps

## Definition of Done Checklist

Before merging any change:

- [ ] `make lint` passes (no flake8 errors)
- [ ] `make test` passes (all unit tests green)
- [ ] New functionality has corresponding tests in `tests/`
- [ ] Documentation updated if public API changed
- [ ] No hardcoded paths or secrets committed
