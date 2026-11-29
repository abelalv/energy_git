# =============================================================================
# RAM Graph Energy — reproducción de figuras y tablas del artículo
# =============================================================================

SHELL := /bin/bash

.DEFAULT_GOAL := help
.PHONY: help install dev pre-commit-install pre-commit lint format format-check test check \
	reproduce tables figures verify-227 e0 verify audit inventory prepare-data build clean

help: ## Muestra esta ayuda
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Crea .venv exactamente desde uv.lock
	uv sync --locked

dev: install pre-commit-install ## Entorno de desarrollo (sync + hooks)

pre-commit-install: ## Instala los hooks de pre-commit
	uv run pre-commit install

pre-commit: ## Ejecuta todos los hooks sobre el repositorio
	uv run pre-commit run --all-files

lint: ## Ruff (lint)
	uv run ruff check .

format: ## Formatea el código con Ruff
	uv run ruff format .

format-check: ## Verifica el formato sin modificarlo
	uv run ruff format --check .

test: ## Ejecuta la suite de pruebas
	uv run pytest

check: lint format-check test ## Verificación completa (lint + formato + pruebas)

reproduce: ## Regenera figuras, tablas y cifras en results/
	uv run python scripts/reproduce.py

tables: ## Regenera solo las tablas y cifras (sin figuras)
	uv run python scripts/reproduce.py --no-figures

figures: reproduce ## Alias de reproduce

verify-227: ## Ejecuta las 227 comprobaciones matemáticas (CPU/float64)
	@tmp=$$(mktemp -d); cp mathematical_checks/verify_mathematics.py $$tmp/; \
		uv run python $$tmp/verify_mathematics.py; status=$$?; rm -rf $$tmp; exit $$status

e0: ## Ejecuta E0 + E1 + regresiones de auditoría (~5 min)
	uv run python -m ram_experiments.cli verify --suite E0,E1,AUDIT --out E0

verify: verify-227 e0 ## Verificación matemática completa (227 checks + E0/E1)

audit: ## Audita el manifiesto y el repositorio
	uv run python -m ram_experiments.cli audit --manifest configs/main_manifest.jsonl --root .

inventory: ## Resume el manifiesto de 610 runs
	uv run python -m ram_experiments.cli inventory --manifest configs/main_manifest.jsonl

prepare-data: ## Descarga MNIST/Fashion-MNIST y crea las particiones deterministas
	uv run python -m ram_experiments.cli prepare-data --datasets mnist,fashion_mnist

build: ## Construye sdist + wheel
	uv build

clean: ## Limpia cachés y artefactos locales
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build htmlcov .coverage E0
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
