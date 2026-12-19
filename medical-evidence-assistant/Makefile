VENV     := .venv
PYTHON   := $(VENV)/bin/python
PIP      := $(VENV)/bin/pip
STREAMLIT := $(VENV)/bin/streamlit

.DEFAULT_GOAL := run

# ─── Setup ────────────────────────────────────────────────────────────────────
.PHONY: install
install:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e .

# ─── Ingest documents ─────────────────────────────────────────────────────────
.PHONY: ingest
ingest:
	$(PYTHON) -m app.ingest

# Clear the vector index and re-ingest from scratch
.PHONY: ingest-rebuild
ingest-rebuild:
	$(PYTHON) -m app.ingest --rebuild

# ─── Run the app ──────────────────────────────────────────────────────────────
.PHONY: run
run:
	ANONYMIZED_TELEMETRY=False $(STREAMLIT) run streamlit_app.py

# ─── Utilities ────────────────────────────────────────────────────────────────
.PHONY: clean-index
clean-index:
	rm -rf data/index/chroma
	@echo "Index deleted.  Run 'make ingest' to rebuild."

.PHONY: test
test:
	$(PYTHON) -m pytest

.PHONY: clean
clean: clean-index
	rm -rf $(VENV) __pycache__ app/__pycache__ .pytest_cache
