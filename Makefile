PYTHON := python3
PIP    := .venv/bin/pip
PY     := .venv/bin/python

.PHONY: help setup install lint format test features audit clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

setup: ## crea el entorno e instala dependencias
	python3 -m venv .venv
	$(PIP) install --upgrade pip -q
	$(PIP) install -r requirements-dev.txt -q
	$(PIP) install -e . -q

install: ## instala dependencias en el venv existente
	$(PIP) install -r requirements-dev.txt -q
	$(PIP) install -e . -q

lint: ## linter
	.venv/bin/ruff check src/

format: ## formatea con black
	.venv/bin/black src/

test: ## tests
	.venv/bin/pytest tests/ -v --tb=short

features: ## construye matrices, registro de seleccion y pipeline (5.9)
	$(PY) -m src.features.build_features

audit: ## muestra el data audit
	$(PY) -c "from src.data.loader import load_all_tables, data_audit; print(data_audit(load_all_tables()).to_string())"

clean: ## elimina caches
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete 2>/dev/null; true
